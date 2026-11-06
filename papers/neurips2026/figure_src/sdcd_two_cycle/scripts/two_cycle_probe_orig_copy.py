#!/usr/bin/env python3
"""Optimize short and long cycles together with SAME raw/SMNC cycle weights.

Reuses the authoritative solver's closure recursion, final-scale readouts and
cycle BCE. No reference-gradient matching, per-cycle weights, continuation,
training-time edge removal, or early stopping is performed. See
``docs/two_cycle_joint_smnc_probe.md`` for the protocol and output definitions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

import torch

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOLVER = ROOT / "src/differentiable_order_wg_newv2_debug.py"
METHODS = ("logdet_only", "raw", "smnc")


@dataclass(frozen=True)
class Settings:
    d: int = 64
    short_length: int = 4
    rho: float = 0.8
    q: float = 0.2
    mu_cycle: float = 10.0
    fidelity_weight: float = 5.0
    s: float = 1.0
    steps: int = 500
    lr: float = 0.2
    threshold: float = 0.1
    tau_g: float = 1.0
    smnc_tau: float = 0.1
    backend: str = "exact"
    optimizer: str = "sgd"
    record_every: int = 5
    device: str = "cpu"

    def validate(self, long_lengths: Sequence[int]) -> None:
        if not long_lengths or len(set(long_lengths)) != len(long_lengths):
            raise ValueError("Supply a nonempty list of distinct --long-lengths.")
        if self.short_length < 2 or any(L < self.short_length for L in long_lengths):
            raise ValueError("Require 2 <= short_length <= every long_length.")
        if self.d < self.short_length + max(long_lengths):
            raise ValueError("d must fit both disjoint cycles: d >= short_length + max(long_lengths).")
        if not (0 < self.threshold < self.q < self.rho < 1):
            raise ValueError("This selective-break probe requires 0 < threshold < q < rho < 1.")
        for name in ("lr", "s", "tau_g", "smnc_tau", "fidelity_weight"):
            x = getattr(self, name)
            if not math.isfinite(x) or x <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not math.isfinite(self.mu_cycle) or self.mu_cycle < 0:
            raise ValueError("mu_cycle must be finite and nonnegative.")
        if self.steps < 1 or self.record_every < 1:
            raise ValueError("steps and record_every must be positive integers.")
        if self.backend not in ("exact", "stable_gemm"):
            raise ValueError("backend must be exact or stable_gemm.")
        if self.optimizer not in ("sgd", "adam"):
            raise ValueError("optimizer must be sgd or adam.")
        device = torch.device(self.device)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("This float64 probe supports CPU or CUDA, not MPS.")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available.")


@dataclass
class Problem:
    d: int
    lengths: tuple[int, ...]
    edge_i: torch.Tensor
    edge_j: torch.Tensor
    target: torch.Tensor
    mask: torch.Tensor

    @property
    def slices(self) -> tuple[slice, ...]:
        offset, result = 0, []
        for length in self.lengths:
            result.append(slice(offset, offset + length))
            offset += length
        return tuple(result)

    def initial_logits(self, tau_g: float) -> torch.Tensor:
        return (tau_g * torch.logit(self.target)).detach().clone().requires_grad_(True)

    def matrices(self, z: torch.Tensor, tau_g: float) -> tuple[torch.Tensor, torch.Tensor]:
        # Every candidate has its own parameter; all other entries remain exactly zero.
        Z = z.new_zeros((self.d, self.d))
        Z[self.edge_i, self.edge_j] = z
        G = torch.sigmoid(Z / tau_g) * self.mask
        return Z, G  # Fixed W_f=1 on support, hence A=G.


def build_problem(d: int, lengths: Sequence[int], rho: float, q: float,
                  device: str = "cpu") -> Problem:
    """Also accepts one cycle for single-cycle regression tests."""
    if not lengths or len(lengths) > 2 or min(lengths) < 2 or sum(lengths) > d:
        raise ValueError("Use one or two cycles with lengths >=2 and a total that fits in d.")
    if not (0 < q < rho < 1):
        raise ValueError("Require 0 < q < rho < 1.")
    sources, targets, values, offset = [], [], [], 0
    for length in lengths:
        sources.extend(range(offset, offset + length))
        targets.extend(list(range(offset + 1, offset + length)) + [offset])
        values.extend([rho] * (length - 1) + [q])
        offset += length
    ei = torch.tensor(sources, dtype=torch.long, device=device)
    ej = torch.tensor(targets, dtype=torch.long, device=device)
    target = torch.tensor(values, dtype=torch.float64, device=device)
    mask = torch.zeros((d, d), dtype=torch.float64, device=device)
    mask[ei, ej] = 1
    return Problem(d, tuple(lengths), ei, ej, target, mask)


def load_solver(path: Path = DEFAULT_SOLVER) -> ModuleType:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Solver not found: {path}. Supply --solver-file.")
    name = "_two_cycle_solver_" + hashlib.sha256(str(path).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load solver from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # Required by dataclasses during import.
    spec.loader.exec_module(module)
    for attr in ("DagmaWGNewV2Config", "DagmaTorchLinearWGNewV2"):
        if not hasattr(module, attr):
            raise ImportError(f"Solver lacks required interface {attr}")
    return module


def make_model(module: ModuleType, p: Problem) -> Any:
    model = module.DagmaTorchLinearWGNewV2(
        d=p.d, work_device=p.target.device, dtype=torch.float64, verbose=False)
    model.edge_allowed_mask = p.mask.clone()
    model.edge_allowed_mask_f32 = p.mask.to(torch.float32)
    model.edge_allowed_bool = p.mask.bool()
    return model


def make_cfg(module: ModuleType, cfg: Settings, method: str) -> Any:
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    return module.DagmaWGNewV2Config(
        tau_g=cfg.tau_g, smnc_tau=cfg.smnc_tau, smnc_scale_tau=0.1,
        smnc_gamma=1.0, smnc_rounds=math.ceil(math.log2(cfg.d)),
        smnc_logit_clip=0.0, head_dtype="float64",
        smnc_matmul_backend=cfg.backend,
        cycle_head="unnorm_final" if method == "raw" else "smnc_final",
        cycle_loss_mode="bce_logits", mu_rel=0.0, verbose=False)


def closure_loss(model: Any, Z: torch.Tensor, head_cfg: Any) -> torch.Tensor:
    """Call the same methods as long_cycle_joint_smnc_probe.smnc_outputs."""
    logG = model._logG_from_Z(Z, head_cfg)
    raw = model._smnc_scale_scores_from_logG(logG, head_cfg, normalize=False)
    norm = model._normalize_raw_scale_scores(raw, head_cfg)
    logits = model._cycle_logit_from_scores(
        logG, norm, head_cfg, raw_scale_scores=raw)
    return model._cycle_loss_from_logit(logits, head_cfg)


def dagma_logdet(G: torch.Tensor, gates: torch.Tensor, p: Problem, s: float) -> torch.Tensor:
    """Differentiable h_s(A), with a valid M-matrix domain check for EACH block.

    Positive full determinant alone is insufficient with two cycles: two
    inadmissible blocks can both have negative determinant and a positive product.
    The exact spectral radius of A*A in a cycle block is exp(mean(2*log(g_e))).
    """
    if not math.isfinite(s) or s <= 0:
        raise ValueError("s must be finite and positive.")
    with torch.no_grad():
        for sl in p.slices:
            if bool((2 * torch.log(gates[sl]).mean() >= math.log(s)).item()):
                raise RuntimeError("Outside DAGMA domain for a cycle block; increase s. No s adjustment was made.")
    eye = torch.eye(p.d, dtype=G.dtype, device=G.device)
    sign, logabsdet = torch.linalg.slogdet(s * eye - G.square())
    if sign.item() <= 0 or not bool(torch.isfinite(logabsdet).item()):
        raise FloatingPointError("Invalid log-determinant.")
    return -logabsdet + p.d * math.log(s)


def objective_parts(z: torch.Tensor, p: Problem, model: Any, head_cfg: Any,
                    cfg: Settings, method: str) -> tuple[torch.Tensor, ...]:
    Z, G = p.matrices(z, cfg.tau_g)
    gates = G[p.edge_i, p.edge_j]
    fidelity = 0.5 * cfg.fidelity_weight * (gates - p.target).square().sum()
    barrier = dagma_logdet(G, gates, p, cfg.s)
    # A graph-connected zero keeps the optional diagnostic differentiable.
    cycle = z.sum() * 0 if method == "logdet_only" else closure_loss(model, Z, head_cfg)
    mu = 0.0 if method == "logdet_only" else cfg.mu_cycle
    total = fidelity + barrier + mu * cycle
    return total, fidelity, barrier, cycle, gates


def threshold_metrics(gates: torch.Tensor, p: Problem, threshold: float) -> dict[str, Any]:
    """Count surviving known cycles, not just surviving designated q-edges."""
    result: dict[str, Any] = {}
    remaining, extra_removed, all_q_removed = 0, 0, True
    for name, sl in zip(("short", "long"), p.slices):
        values = gates[sl].detach()
        target = p.target[sl]
        removed = values < threshold  # Equality is retained, as in the single-cycle probe.
        broken = bool(removed.any().item())
        path_removed = int(removed[:-1].sum().item())
        q_removed = bool(removed[-1].item())
        remaining += int(not broken)
        extra_removed += path_removed
        all_q_removed = all_q_removed and q_removed
        result.update({
            f"{name}_q_gate": float(values[-1]),
            f"{name}_min_gate": float(values.min()),
            f"{name}_broken": broken,
            f"{name}_q_removed": q_removed,
            f"{name}_removed_edges": int(removed.sum()),
            f"{name}_path_removed": path_removed,
            f"{name}_path_retention": float(values[:-1].sum() / target[:-1].sum()),
            f"{name}_path_min_gate": float(values[:-1].min()),
        })
    result.update(remaining_cycles=remaining, dag_success=(remaining == 0),
                  extra_path_edges_removed=extra_removed,
                  selective_success=bool(all_q_removed and extra_removed == 0))
    return result


def is_dag_after_threshold(gates: torch.Tensor, p: Problem, threshold: float) -> bool:
    """Independent Kahn check on the full thresholded adjacency."""
    adjacency: list[list[int]] = [[] for _ in range(p.d)]
    indegree = [0] * p.d
    for i, j, g in zip(p.edge_i.tolist(), p.edge_j.tolist(), gates.detach().cpu().tolist()):
        if g >= threshold:
            adjacency[i].append(j)
            indegree[j] += 1
    ready = [i for i, degree in enumerate(indegree) if degree == 0]
    seen = 0
    while ready:
        i = ready.pop()
        seen += 1
        for j in adjacency[i]:
            indegree[j] -= 1
            if indegree[j] == 0:
                ready.append(j)
    return seen == p.d


def run_variant(module: ModuleType, cfg: Settings, p: Problem, method: str
                ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if len(p.lengths) != 2 or p.d != cfg.d:
        raise ValueError("run_variant requires two cycles at the configured ambient dimension.")
    model, head_cfg = make_model(module, p), make_cfg(module, cfg, method)
    z = p.initial_logits(cfg.tau_g)
    if cfg.optimizer == "sgd":
        optimizer = torch.optim.SGD([z], lr=cfg.lr)
    else:
        optimizer = torch.optim.Adam([z], lr=cfg.lr, betas=(0.99, 0.999), eps=1e-8)
    metadata = {"method": method, "d": p.d, "short_length": p.lengths[0],
                "long_length": p.lengths[1], "mu_cycle": 0.0 if method == "logdet_only" else cfg.mu_cycle}
    first: dict[str, int | None] = {key: None for key in (
        "short_broken", "long_broken", "dag_success", "selective_success")}
    stable_since: dict[str, int | None] = dict(first)
    trace, diagnostics = [], []
    start = time.perf_counter()
    if p.target.is_cuda:
        torch.cuda.synchronize(p.target.device)
        start = time.perf_counter()
    for step in range(cfg.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total, fid, barrier, cyc, gates = objective_parts(z, p, model, head_cfg, cfg, method)
        if not bool(torch.isfinite(total).item()) or not bool(torch.isfinite(gates).all().item()):
            raise FloatingPointError(f"Nonfinite state: {metadata}, step={step}.")
        metrics = threshold_metrics(gates, p, cfg.threshold)
        for key in first:
            if metrics[key]:
                if first[key] is None:
                    first[key] = step
                if stable_since[key] is None:
                    stable_since[key] = step
            else:
                stable_since[key] = None
        # These diagnostics never rescale losses or affect training.
        if step == 0:
            grads = [torch.autograd.grad(loss, z, retain_graph=True)[0]
                     for loss in (fid, barrier, cyc, total)]
            for name, sl in zip(("short", "long"), p.slices):
                qi = sl.stop - 1
                diagnostics.append({**metadata, "cycle": name, "cycle_length": sl.stop - sl.start,
                    "grad_fidelity_z_q": float(grads[0][qi]),
                    "grad_logdet_z_q": float(grads[1][qi]),
                    "grad_cycle_z_q": float(grads[2][qi]),
                    "weighted_grad_cycle_z_q": metadata["mu_cycle"] * float(grads[2][qi]),
                    "grad_total_z_q": float(grads[3][qi])})
        if step % cfg.record_every == 0 or step == cfg.steps:
            trace.append({**metadata, "step": step, "objective": float(total.detach()),
                          "fidelity_loss": float(fid.detach()), "logdet_loss": float(barrier.detach()),
                          "cycle_loss": float(cyc.detach()), **metrics})
        if step == cfg.steps:
            break
        total.backward()
        if z.grad is None or not bool(torch.isfinite(z.grad).all().item()):
            raise FloatingPointError(f"Nonfinite gradient: {metadata}, step={step}.")
        optimizer.step()
        # Never threshold, freeze edges, or stop when a cycle first breaks.
    if p.target.is_cuda:
        torch.cuda.synchronize(p.target.device)
    final = dict(trace[-1])
    checked = is_dag_after_threshold(gates, p, cfg.threshold)
    if checked != final["dag_success"]:
        raise AssertionError("Known-cycle count disagrees with full graph DAG check.")
    final.update(steps_completed=cfg.steps, wall_seconds=time.perf_counter() - start,
                 dag_check=checked, final_edge_gates=gates.detach().cpu().tolist(),
                 **{f"first_{key}_step": value for key, value in first.items()},
                 **{f"stable_{key}_from_step": value for key, value in stable_since.items()})
    return final, trace, diagnostics


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty result table: {path}")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def source_metadata(path: Path) -> dict[str, str]:
    raw = path.read_bytes()
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(),
            "git_blob_sha1": hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()}


def plot_traces(rows: list[dict[str, Any]], folder: Path, cfg: Settings) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    # One metric per figure. Default color cycle; no custom color/style palette.
    for L in sorted({r["long_length"] for r in rows}):
        pair_rows = [r for r in rows if r["long_length"] == L]
        for key, label in (("short_q_gate", "Short-cycle q-edge gate"),
                           ("long_q_gate", "Long-cycle q-edge gate"),
                           ("remaining_cycles", "Remaining directed cycles"),
                           ("short_path_retention", "Short-cycle path-gate retention"),
                           ("long_path_retention", "Long-cycle path-gate retention")):
            fig, ax = plt.subplots(figsize=(6.4, 4.3))
            for method in METHODS:
                selected = [r for r in pair_rows if r["method"] == method]
                ax.plot([r["step"] for r in selected], [r[key] for r in selected], label=method)
            if key.endswith("q_gate"):
                ax.axhline(cfg.threshold, linestyle="--", label="Removal threshold")
                ax.set_ylim(bottom=0)
            if key == "remaining_cycles":
                ax.set_yticks([0, 1, 2])
            ax.set(xlabel="Optimization step", ylabel=label,
                   title=f"Lengths ({cfg.short_length}, {L}); d={cfg.d}; cycle weight={cfg.mu_cycle:g}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(folder / f"Ls{cfg.short_length}_Ll{L}_{key}.png", dpi=180)
            plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-file", type=Path, default=DEFAULT_SOLVER)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/two_cycle_joint_smnc")
    parser.add_argument("--long-lengths", default="4,16,24,32",
                        help="Comma-separated lengths; 4,4 is an equal-length control.")
    for name in ("d", "short_length", "steps", "record_every"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(Settings(), name))
    for name in ("rho", "q", "mu_cycle", "fidelity_weight", "s", "lr", "threshold", "tau_g", "smnc_tau"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(Settings(), name))
    parser.add_argument("--smnc-matmul-backend", dest="backend", choices=("exact", "stable_gemm"), default="exact")
    parser.add_argument("--optimizer", choices=("sgd", "adam"), default="sgd")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate all initial objectives/gradients; do not train or write results.")
    parser.add_argument("--overwrite", action="store_true", help="Replace known output files in an existing nonempty output directory.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = Settings(**{key: getattr(args, key) for key in Settings.__dataclass_fields__})
    lengths = [int(x.strip()) for x in args.long_lengths.split(",") if x.strip()]
    cfg.validate(lengths)
    if args.num_threads < 1:
        raise ValueError("num_threads must be positive.")
    torch.set_num_threads(args.num_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    module = load_solver(args.solver_file)
    problems = [build_problem(cfg.d, (cfg.short_length, L), cfg.rho, cfg.q, cfg.device) for L in lengths]
    # Preflight every pair/method before starting any run or creating output files.
    for p in problems:
        for method in METHODS:
            z = p.initial_logits(cfg.tau_g)
            parts = objective_parts(z, p, make_model(module, p), make_cfg(module, cfg, method), cfg, method)
            grad = torch.autograd.grad(parts[0], z)[0]
            if not bool(torch.isfinite(parts[0]).item()) or not bool(torch.isfinite(grad).all().item()):
                raise FloatingPointError(f"Preflight failed for {p.lengths}, {method}.")
    plan = {**asdict(cfg), "long_lengths": lengths, "methods": list(METHODS),
            "runs": len(lengths) * len(METHODS), "rounds": math.ceil(math.log2(cfg.d)),
            "normalizer": 2 ** math.ceil(math.log2(cfg.d)), "gradient_matching": False,
            "dtype": "float64", "head_dtype": "float64", "head_logit_clip": 0,
            "num_threads": args.num_threads, "solver": source_metadata(args.solver_file.expanduser()),
            "runner": source_metadata(Path(__file__)), "torch_version": str(torch.__version__)}
    try:
        plan["git_head"] = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        plan["git_head"] = None
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        print("Preflight passed. No optimization or output writes performed.")
        return 0
    out = args.out_dir.expanduser().resolve()
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is nonempty: {out}; choose another or pass --overwrite.")
    if not args.no_plots:
        try:
            import matplotlib  # noqa: F401
        except ImportError as exc:
            raise ImportError("Install matplotlib or pass --no-plots.") from exc
    out.mkdir(parents=True, exist_ok=True)
    # Do not let an interrupted overwrite retain a stale completion marker/table.
    for name in ("COMPLETED.json", "optimization_summary.csv", "trajectories.csv",
                 "initial_gradients.csv", "final_edges.csv"):
        (out / name).unlink(missing_ok=True)
    (out / "config.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    summaries, traces, gradients, edge_rows = [], [], [], []
    for p in problems:
        for method in METHODS:
            final, trace, grad = run_variant(module, cfg, p, method)
            edge_values = final.pop("final_edge_gates")
            summaries.append(final)
            traces.extend(trace)
            gradients.extend(grad)
            for name, sl in zip(("short", "long"), p.slices):
                for index in range(sl.start, sl.stop):
                    edge_rows.append({"method": method, "short_length": p.lengths[0],
                        "long_length": p.lengths[1], "cycle": name,
                        "source": int(p.edge_i[index]), "target": int(p.edge_j[index]),
                        "role": "q" if index == sl.stop - 1 else "path",
                        "initial_gate": float(p.target[index]), "final_gate": edge_values[index],
                        "removed": edge_values[index] < cfg.threshold})
            # Checkpoint completed runs so interrupted jobs retain their results.
            for filename, data in (("optimization_summary.csv", summaries), ("trajectories.csv", traces),
                                   ("initial_gradients.csv", gradients), ("final_edges.csv", edge_rows)):
                write_csv(out / filename, data)
            print(f"L=({p.lengths[0]},{p.lengths[1]}) {method:12s} "
                  f"q=({final['short_q_gate']:.6g},{final['long_q_gate']:.6g}) "
                  f"remaining={final['remaining_cycles']} selective={final['selective_success']}", flush=True)
    if not args.no_plots:
        plot_traces(traces, out / "plots", cfg)
    (out / "COMPLETED.json").write_text(json.dumps({"runs_completed": len(summaries), "settings": asdict(cfg)}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(summaries)} completed runs to {out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
