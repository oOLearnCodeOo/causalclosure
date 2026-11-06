#!/usr/bin/env python3

"""

Controlled long-cycle probe for the joint DAGMA log-det + SMNC cycle head.

The script imports the existing WG/SMNC solver and reuses its closure implementation.

It studies a sparse directed cycle embedded in a fixed d-dimensional graph:

    1 -> 2 -> ... -> L -> 1,

where the first L-1 gates have strength rho and one designated edge has strength q.

The probe supports q < rho, q ~= rho, q == rho, and q > rho.  Only these L

candidate edges are allowed; every other edge is masked as truly absent.

The controlled objective is

    J(Z) = fidelity_weight / 2 * ||G_edges(Z) - G0_edges||_2^2

           + mu_logdet * h_logdet(A)

           + mu_smnc * h_SMNC,gamma(G),

with a fixed unit weight matrix on the candidate cycle, so A = G on those edges.

The fidelity term supplies an edge-specific deletion cost.  Metrics are defined

against the complete minimum-cost edge set, so they remain meaningful when the

q edge is not the cheapest edge or when several edges are tied.

Outputs

-------

- gradient_probe.csv: initial log-det, SMNC, and joint gradients.

- optimization_summary.csv: per-run regime-aware break and retention metrics.

- optimization_aggregate.csv: success rates and mean/std metrics across replicates.

- trajectories.csv: optimization traces, including continuation-stage metadata.

- stage_summary.csv: per-stage warm-start results for s-continuation runs.

- calibration.json: short-cycle gradient-matching coefficient.

- backend_check.csv: optional stable_gemm versus exact comparison.

- Per-profile PNG figures under plots/rho_<rho>_q_<q>/ when matplotlib is available.

Example

-------

python long_cycle_joint_smnc_probe.py \\

  --solver-file src/differentiable_order_wg_newv2_debug.py \\

  --out-dir long_cycle_joint_probe_results \\

  --d 32 --lengths 4,8,16,24,32 --reference-length 4 \\

  --rho 0.8 --q-values 0.2,0.7,0.8,0.9 \\

  --mu-smnc 10 --fidelity-weight 5 \\

  --optimizer sgd --lr 0.2 --steps 500 \\

  --cycle-head smnc_final --head-dtype float64 \\

  --smnc-matmul-backend exact --smnc-logit-clip 0

A single invocation can run both a fixed-s probe and a warm-start DAGMA-style
s-continuation probe. Results are written to separate protocol subdirectories.

The gradient-matched gamma=1 head is diagnostic-only by default. Add
``--run-matched-optimization`` only when its optimization trajectory is explicitly needed.

For tied regimes, add e.g. ``--num-seeds 10 --gate-perturbation 0.001``.

"""

from __future__ import annotations

import argparse

import csv

import importlib.util

import json

import math

import random

import sys

import warnings

from dataclasses import asdict, dataclass

from pathlib import Path

from types import ModuleType

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import torch



torch.set_default_dtype(torch.float64)

torch.backends.cuda.matmul.allow_tf32 = False

torch.backends.cudnn.allow_tf32 = False



@dataclass(frozen=True)

class Variant:

    name: str

    gamma: float

    mu_smnc: float

    calibration: str

    penalty: str = "smnc"


@dataclass(frozen=True)
class SProtocol:
    name: str
    s_values: Tuple[float, ...]
    steps_per_stage: int


@dataclass

class CycleProblem:

    d: int

    L: int

    rho: float

    q: float

    regime: str

    q_edge_index: int

    q_position: str

    replicate: int

    seed: int

    gate_perturbation: float

    edge_i: torch.Tensor

    edge_j: torch.Tensor

    target_gates: torch.Tensor

    base_Z: torch.Tensor

    allowed_mask: torch.Tensor

    fixed_weights: torch.Tensor



# -----------------------------------------------------------------------------

# General utilities

# -----------------------------------------------------------------------------



def set_all_seeds(seed: int) -> None:

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)



def parse_int_list(text: str) -> List[int]:

    values = [int(part.strip()) for part in str(text).split(",") if part.strip()]

    if not values:

        raise ValueError("Expected at least one integer in --lengths.")

    return values



def parse_float_list(text: str) -> List[float]:

    values = [float(part.strip()) for part in str(text).split(",") if part.strip()]

    if not values:

        raise ValueError("Expected at least one floating-point value.")

    return values



def protocol_float_tag(value: float) -> str:
    text = f"{float(value):g}"
    if "." not in text and "e" not in text.lower():
        text = text + ".0"
    return text.replace("-", "m").replace(".", "p").replace("+", "")


def s_protocol_dirname(name: str, s_values: Sequence[float]) -> str:
    if name == "fixed_s":
        return f"s_fixed_{protocol_float_tag(float(s_values[0]))}"
    joined = "_".join(protocol_float_tag(float(value)) for value in s_values)
    return f"s_continuation_{joined}"


def logdet_domain_valid(A: torch.Tensor, s: float) -> bool:
    if float(s) <= 0.0:
        return False
    d = int(A.shape[0])
    I = torch.eye(d, device=A.device, dtype=A.dtype)
    sign, logabsdet = torch.linalg.slogdet(float(s) * I - (A * A))
    return bool((sign > 0).item()) and bool(torch.isfinite(logabsdet).item())


def parse_strength_pairs(text: str) -> List[Tuple[float, float]]:

    pairs: List[Tuple[float, float]] = []

    for item in str(text).split(","):

        item = item.strip()

        if not item:

            continue

        parts = [part.strip() for part in item.split(":")]

        if len(parts) != 2:

            raise ValueError(

                "--strength-pairs must use rho:q entries, e.g. 0.8:0.2,0.8:0.9"

            )

        pairs.append((float(parts[0]), float(parts[1])))

    if not pairs:

        raise ValueError("Expected at least one rho:q entry in --strength-pairs.")

    return pairs



def scalar(x: torch.Tensor) -> float:

    return float(x.detach().cpu().item())



def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:

        path.write_text("", encoding="utf-8")

        return

    fieldnames: List[str] = []

    seen = set()

    for row in rows:

        for key in row.keys():

            if key not in seen:

                seen.add(key)

                fieldnames.append(str(key))

    with path.open("w", encoding="utf-8", newline="") as handle:

        writer = csv.DictWriter(handle, fieldnames=fieldnames)

        writer.writeheader()

        for row in rows:

            writer.writerow(dict(row))



def write_json(path: Path, payload: Mapping[str, Any]) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as handle:

        json.dump(payload, handle, ensure_ascii=False, indent=2)



def load_solver_module(solver_file: Optional[Path]) -> ModuleType:

    """Load the supplied solver file, including filenames containing parentheses."""

    if solver_file is None:

        try:

            import differentiable_order_wg_newv2_debug as module  # type: ignore

            return module

        except ImportError as exc:

            raise FileNotFoundError(

                "Could not import differentiable_order_wg_newv2_debug. "

                "Pass --solver-file /path/to/differentiable_order_wg_newv2_debug.py."

            ) from exc

    path = solver_file.expanduser().resolve()

    if not path.exists():

        raise FileNotFoundError(f"Solver file does not exist: {path}")

    module_name = "_wg_smnc_solver_for_long_cycle_probe"

    spec = importlib.util.spec_from_file_location(module_name, path)

    if spec is None or spec.loader is None:

        raise ImportError(f"Could not create an import specification for {path}")

    module = importlib.util.module_from_spec(spec)

    sys.modules[module_name] = module

    spec.loader.exec_module(module)

    return module



def logit_probability(p: float) -> float:

    if not (0.0 < float(p) < 1.0):

        raise ValueError(f"Gate probability must lie in (0,1), got {p}")

    return math.log(float(p) / (1.0 - float(p)))



def strength_regime(rho: float, q: float, approx_tol: float) -> str:

    delta = float(q) - float(rho)

    if math.isclose(delta, 0.0, rel_tol=0.0, abs_tol=1e-12):

        return "q_eq_rho"

    if delta < 0.0:

        if abs(delta) <= float(approx_tol) + 1e-12:

            return "q_approx_lt_rho"

        return "q_lt_rho"

    return "q_gt_rho"



def resolve_q_edge_index(L: int, position: str) -> int:

    key = str(position).strip().lower()

    if key == "closing":

        return int(L) - 1

    if key == "early":

        return 0

    if key == "middle":

        # Edge m -> m+1 for one-indexed m=floor(L/2).

        return max(0, int(L) // 2 - 1)

    raise ValueError(f"Unknown q-edge position: {position!r}")



# -----------------------------------------------------------------------------

# Controlled graph construction

# -----------------------------------------------------------------------------



def build_cycle_problem(

    *,

    d: int,

    L: int,

    rho: float,

    q: float,

    device: torch.device,

    dtype: torch.dtype,

    z_diag: float,

    q_position: str = "closing",

    approx_tol: float = 0.15,

    gate_perturbation: float = 0.0,

    seed: int = 0,

    replicate: int = 0,

) -> CycleProblem:

    if d < 2:

        raise ValueError("d must be at least 2.")

    if not (2 <= L <= d):

        raise ValueError(f"Cycle length must satisfy 2 <= L <= d; got L={L}, d={d}.")

    if not (0.0 < float(rho) < 1.0 and 0.0 < float(q) < 1.0):

        raise ValueError(f"Expected rho and q in (0,1), got q={q}, rho={rho}.")

    if float(gate_perturbation) < 0.0:

        raise ValueError("gate_perturbation must be non-negative.")

    edge_i = torch.arange(L, device=device, dtype=torch.long)

    edge_j = torch.cat(

        [

            torch.arange(1, L, device=device, dtype=torch.long),

            torch.zeros(1, device=device, dtype=torch.long),

        ]

    )

    target_gates = torch.full((L,), float(rho), device=device, dtype=dtype)

    q_edge_index = resolve_q_edge_index(L, q_position)

    target_gates[q_edge_index] = float(q)

    if float(gate_perturbation) > 0.0:

        rng = np.random.default_rng(int(seed))

        noise = torch.as_tensor(

            rng.uniform(-float(gate_perturbation), float(gate_perturbation), size=L),

            device=device,

            dtype=dtype,

        )

        target_gates = (target_gates + noise).clamp(min=1e-6, max=1.0 - 1e-6)

    # Values outside the candidate cycle do not matter after masking, but a finite

    # base tensor keeps construction simple and avoids accidental NaNs.

    base_Z = torch.zeros((d, d), device=device, dtype=dtype)

    base_Z.fill_diagonal_(float(z_diag))

    allowed_mask = torch.zeros((d, d), device=device, dtype=dtype)

    allowed_mask[edge_i, edge_j] = 1.0

    # Unit weights isolate gate-level cycle behavior while retaining A = W_f o G.

    fixed_weights = allowed_mask.clone()

    return CycleProblem(

        d=d,

        L=L,

        rho=float(rho),

        q=float(q),

        regime=strength_regime(rho, q, approx_tol),

        q_edge_index=int(q_edge_index),

        q_position=str(q_position),

        replicate=int(replicate),

        seed=int(seed),

        gate_perturbation=float(gate_perturbation),

        edge_i=edge_i,

        edge_j=edge_j,

        target_gates=target_gates,

        base_Z=base_Z,

        allowed_mask=allowed_mask,

        fixed_weights=fixed_weights,

    )



def configure_exact_candidate_mask(model: Any, problem: CycleProblem) -> None:

    """Make all non-cycle edges truly absent in the imported SMNC implementation."""

    model.edge_allowed_mask = problem.allowed_mask.clone()

    model.edge_allowed_mask_f32 = problem.allowed_mask.to(torch.float32)

    model.edge_allowed_bool = problem.allowed_mask.bool()



def initial_edge_logits(problem: CycleProblem, tau_g: float) -> torch.Tensor:

    values = [logit_probability(float(p)) for p in problem.target_gates.detach().cpu().tolist()]

    return torch.tensor(

        [float(tau_g) * value for value in values],

        device=problem.target_gates.device,

        dtype=problem.target_gates.dtype,

        requires_grad=True,

    )



def assemble_Z(problem: CycleProblem, edge_logits: torch.Tensor) -> torch.Tensor:

    Z = problem.base_Z.clone()

    Z[problem.edge_i, problem.edge_j] = edge_logits

    return Z



def build_G_A(problem: CycleProblem, Z: torch.Tensor, tau_g: float) -> Tuple[torch.Tensor, torch.Tensor]:

    tau = max(float(tau_g), 1e-12)

    G = torch.sigmoid(Z / tau) * problem.allowed_mask

    A = problem.fixed_weights * G

    return G, A



# -----------------------------------------------------------------------------

# Exact same barrier formula and imported SMNC head

# -----------------------------------------------------------------------------



def dagma_logdet(A: torch.Tensor, s: float) -> torch.Tensor:

    """Differentiable form of -log det(sI - A o A) + d log(s)."""

    if float(s) <= 0.0:

        raise ValueError("DAGMA barrier parameter s must be positive.")

    d = int(A.shape[0])

    I = torch.eye(d, device=A.device, dtype=A.dtype)

    matrix = float(s) * I - (A * A)

    sign, logabsdet = torch.linalg.slogdet(matrix)

    if bool(torch.any(sign <= 0).item()):

        raise RuntimeError(

            "The controlled candidate left the DAGMA log-det domain. "

            "Increase --s or reduce rho/q."

        )

    return -logabsdet + float(d) * math.log(float(s))


# -----------------------------------------------------------------------------
# SDCD spectral-radius penalty: a faithful port of SDCD's PowerIterationGradient
# (azizilab/sdcd @909feb3, sdcd/models/modules.py). Mirrors init_eigenvect's
# construction-time iteration, one_iteration's A+eps update rule, and
# compute_gradient's detached outer(u,v)/(u.v+eps) Perron-gradient trick, with
# u,v warm-started (persisted) across every call, exactly as the real module's
# registered buffers persist across training steps.
# -----------------------------------------------------------------------------


def _pi_normalize(v: torch.Tensor) -> torch.Tensor:
    return v / torch.linalg.vector_norm(v)


class PowerIterationGradient:
    """Spectral-radius penalty via warm-started power iteration (SDCD-faithful).

    ``step_penalty`` performs ``n_iter`` more power-iteration updates (advancing
    the persisted ``u``/``v`` state) and returns the Rayleigh-quotient penalty,
    matching one call to the real module's ``compute_gradient`` inside a
    training step. ``peek_penalty`` evaluates the penalty at the *current*
    ``u``/``v`` without advancing them, for diagnostic/logging reads that must
    not consume extra warm-start iterations between real optimizer steps.
    """

    def __init__(
        self,
        d: int,
        init_adj_mtx: torch.Tensor,
        n_iter: int = 15,
        eps: float = 1e-6,
    ) -> None:
        self.d = int(d)
        self.n_iter = int(n_iter)
        self.eps = float(eps)
        device = init_adj_mtx.device
        dtype = init_adj_mtx.dtype
        self.u = _pi_normalize(torch.ones(self.d, device=device, dtype=dtype))
        self.v = _pi_normalize(torch.ones(self.d, device=device, dtype=dtype))
        # init_eigenvect() in SDCD iterates n_iter times on the initial adjacency
        # before any training step occurs.
        self._advance(init_adj_mtx, self.n_iter)

    def _advance(self, adj_mtx: torch.Tensor, n: int) -> None:
        with torch.no_grad():
            A = adj_mtx.detach() + self.eps
            for _ in range(int(n)):
                self.u = _pi_normalize(A.T @ self.u)
                self.v = _pi_normalize(A @ self.v)

    def _rayleigh_penalty(self, adj_mtx: torch.Tensor) -> torch.Tensor:
        grad = torch.outer(self.u, self.v) / (torch.dot(self.u, self.v) + self.eps)
        return (grad.detach() * adj_mtx).sum()

    def step_penalty(self, adj_mtx: torch.Tensor) -> torch.Tensor:
        self._advance(adj_mtx, self.n_iter)
        return self._rayleigh_penalty(adj_mtx)

    def peek_penalty(self, adj_mtx: torch.Tensor) -> torch.Tensor:
        return self._rayleigh_penalty(adj_mtx)


def make_cfg(

    ConfigClass: Any,

    args: argparse.Namespace,

    *,

    gamma: float,

    L: int,

) -> Any:

    if args.rounds_mode == "fixed_d":

        rounds = int(args.smnc_rounds)

    elif args.rounds_mode == "min_cover":

        rounds = int(math.ceil(math.log2(max(L, 2))))

    else:

        raise ValueError(f"Unknown rounds mode: {args.rounds_mode}")

    return ConfigClass(

        tau_g=float(args.tau_g),

        z_diag=float(args.z_diag),

        smnc_tau=float(args.smnc_tau),

        smnc_scale_tau=float(args.smnc_scale_tau),

        smnc_gamma=float(gamma),

        smnc_rounds=int(rounds),

        smnc_logit_clip=float(args.smnc_logit_clip),

        head_dtype=str(args.head_dtype),

        smnc_matmul_backend=str(args.smnc_matmul_backend),

        cycle_head=str(args.cycle_head),

        cycle_scales=str(args.cycle_scales),

        cycle_loss_mode="bce_logits",

        verbose=False,

    )



def head_dtype_from_cfg(cfg: Any, backbone_dtype: torch.dtype) -> torch.dtype:

    return torch.float32 if str(cfg.head_dtype) == "float32" else backbone_dtype



def smnc_outputs(model: Any, Z: torch.Tensor, cfg: Any) -> Dict[str, torch.Tensor]:

    """Use the imported closure recursion, normalization, readout, and BCE loss."""

    Z_head = Z.to(dtype=head_dtype_from_cfg(cfg, Z.dtype))

    logG = model._logG_from_Z(Z_head, cfg)

    raw_scores = model._smnc_scale_scores_from_logG(logG, cfg, normalize=False)

    norm_scores = model._normalize_raw_scale_scores(raw_scores, cfg)

    cycle_logit = model._cycle_logit_from_scores(

        logG,

        norm_scores,

        cfg,

        raw_scale_scores=raw_scores,

    )

    cycle_loss = model._cycle_loss_from_logit(cycle_logit, cfg)

    return {

        "loss": cycle_loss,

        "cycle_logit": cycle_logit,

        "raw_scores": raw_scores,

        "norm_scores": norm_scores,

        "logG": logG,

    }



def active_diag_stats(cycle_logit: torch.Tensor, L: int) -> Dict[str, float]:

    diag = torch.diagonal(cycle_logit, 0)[:L]

    return {

        "active_diag_logit_mean": scalar(diag.mean()),

        "active_diag_logit_min": scalar(diag.min()),

        "active_diag_logit_max": scalar(diag.max()),

    }



# -----------------------------------------------------------------------------

# Gradient diagnostics and calibration

# -----------------------------------------------------------------------------



def problem_metadata(problem: CycleProblem) -> Dict[str, Any]:

    return {

        "rho": float(problem.rho),

        "q": float(problem.q),

        "regime": str(problem.regime),

        "q_position": str(problem.q_position),

        "q_edge_index": int(problem.q_edge_index),

        "replicate": int(problem.replicate),

        "seed": int(problem.seed),

        "gate_perturbation": float(problem.gate_perturbation),

    }



def min_cost_edge_mask(target_gates: torch.Tensor, threshold: float) -> torch.Tensor:

    costs = 0.5 * (target_gates - float(threshold)).square()

    min_cost = costs.min()

    atol = max(1e-14, 1e-10 * max(abs(scalar(min_cost)), 1.0))

    return torch.isclose(costs, min_cost, rtol=1e-9, atol=atol)



def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> float:

    selected = values[mask]

    if int(selected.numel()) == 0:

        return float("nan")

    return scalar(selected.mean())



def initial_gradient_components(

    *,

    model: Any,

    ConfigClass: Any,

    problem: CycleProblem,

    args: argparse.Namespace,

    gamma: float,

) -> Dict[str, Any]:

    cfg = make_cfg(ConfigClass, args, gamma=gamma, L=problem.L)

    edge_logits = initial_edge_logits(problem, tau_g=float(args.tau_g))

    Z = assemble_Z(problem, edge_logits)

    _, A = build_G_A(problem, Z, tau_g=float(args.tau_g))

    ld_loss = dagma_logdet(A, s=float(args.s))

    smnc = smnc_outputs(model, Z, cfg)

    smnc_loss = smnc["loss"]

    grad_ld = torch.autograd.grad(ld_loss, edge_logits, retain_graph=True)[0]

    grad_smnc = torch.autograd.grad(smnc_loss, edge_logits)[0]

    # Verify the differentiable formula against the existing no-grad evaluator.

    with torch.no_grad():

        imported_ld = model._h_value(A.detach(), float(args.s))

    ld_check_abs_error = abs(scalar(ld_loss) - scalar(imported_ld))

    diag_stats = active_diag_stats(smnc["cycle_logit"], problem.L)

    min_cost_mask = min_cost_edge_mask(problem.target_gates, float(args.break_threshold))

    non_min_cost_mask = ~min_cost_mask

    q_idx = int(problem.q_edge_index)

    path_mask = torch.ones(problem.L, device=grad_ld.device, dtype=torch.bool)

    path_mask[q_idx] = False

    result: Dict[str, Any] = {

        **problem_metadata(problem),

        "L": int(problem.L),

        "gamma": float(gamma),

        "logdet_loss": scalar(ld_loss),

        "smnc_loss": scalar(smnc_loss),

        "min_cost_edge_count": int(min_cost_mask.sum().item()),

        "grad_z_q_edge_logdet": scalar(grad_ld[q_idx]),

        "grad_z_q_edge_smnc": scalar(grad_smnc[q_idx]),

        "grad_z_path_mean_logdet": masked_mean(grad_ld, path_mask),

        "grad_z_path_mean_smnc": masked_mean(grad_smnc, path_mask),

        "grad_z_min_cost_mean_logdet": masked_mean(grad_ld, min_cost_mask),

        "grad_z_min_cost_mean_smnc": masked_mean(grad_smnc, min_cost_mask),

        "grad_z_non_min_cost_mean_logdet": masked_mean(grad_ld, non_min_cost_mask),

        "grad_z_non_min_cost_mean_smnc": masked_mean(grad_smnc, non_min_cost_mask),

        # Backward-compatible aliases: the old probe always put q on the closing edge.

        "grad_z_weak_logdet": scalar(grad_ld[q_idx]),

        "grad_z_weak_smnc": scalar(grad_smnc[q_idx]),

        "grad_z_strong_mean_logdet": masked_mean(grad_ld, path_mask),

        "grad_z_strong_mean_smnc": masked_mean(grad_smnc, path_mask),

        "grad_z_smnc_norm": scalar(torch.linalg.vector_norm(grad_smnc)),

        "grad_z_smnc_zero_fraction": scalar((grad_smnc.abs() <= 1e-30).to(torch.float64).mean()),

        "ld_formula_check_abs_error": float(ld_check_abs_error),

        **diag_stats,

    }

    return result



def build_variants(

    *,

    base_mu_smnc: float,

    match_factor: float,

) -> List[Variant]:

    return [

        Variant("logdet_only", gamma=1.0, mu_smnc=0.0, calibration="none"),

        Variant("joint_gamma0_same", gamma=0.0, mu_smnc=float(base_mu_smnc), calibration="same_weight"),

        Variant("joint_gamma1_same", gamma=1.0, mu_smnc=float(base_mu_smnc), calibration="same_weight"),

        Variant(

            "joint_gamma1_matched",

            gamma=1.0,

            mu_smnc=float(base_mu_smnc) * float(match_factor),

            calibration="match_gamma0_at_reference_length",

        ),

    ]



def make_gradient_rows(

    *,

    components_by_key: Mapping[Tuple[float, float, int, float], Mapping[str, Any]],

    variants: Sequence[Variant],

    args: argparse.Namespace,

    lengths: Sequence[int],

    rho: float,

    q: float,

) -> List[Dict[str, Any]]:

    rows: List[Dict[str, Any]] = []

    for L in lengths:

        for variant in variants:

            comp = components_by_key[(float(rho), float(q), int(L), float(variant.gamma))]

            q_ld_grad = float(comp["grad_z_q_edge_logdet"])

            q_smnc_grad = float(comp["grad_z_q_edge_smnc"])

            min_ld_grad = float(comp["grad_z_min_cost_mean_logdet"])

            min_smnc_grad = float(comp["grad_z_min_cost_mean_smnc"])

            q_joint = float(args.mu_logdet) * q_ld_grad + float(variant.mu_smnc) * q_smnc_grad

            min_cost_joint = float(args.mu_logdet) * min_ld_grad + float(variant.mu_smnc) * min_smnc_grad

            path_joint = (

                float(args.mu_logdet) * float(comp["grad_z_path_mean_logdet"])

                + float(variant.mu_smnc) * float(comp["grad_z_path_mean_smnc"])

            )

            rows.append(

                {

                    "variant": variant.name,

                    "calibration": variant.calibration,

                    "L": int(L),

                    "gamma": float(variant.gamma),

                    "mu_logdet": float(args.mu_logdet),

                    "mu_smnc": float(variant.mu_smnc),

                    **dict(comp),

                    "weighted_grad_z_q_edge_logdet": float(args.mu_logdet) * q_ld_grad,

                    "weighted_grad_z_q_edge_smnc": float(variant.mu_smnc) * q_smnc_grad,

                    "grad_z_q_edge_joint": q_joint,

                    "grad_z_min_cost_mean_joint": min_cost_joint,

                    "grad_z_path_mean_joint": path_joint,

                    # Backward-compatible aliases for the original q<rho experiment.

                    "weighted_grad_z_weak_logdet": float(args.mu_logdet) * q_ld_grad,

                    "weighted_grad_z_weak_smnc": float(variant.mu_smnc) * q_smnc_grad,

                    "grad_z_weak_joint": q_joint,

                    "grad_z_strong_mean_joint": path_joint,

                    "weak_over_strong_joint_abs": abs(q_joint) / max(abs(path_joint), 1e-300),

                }

            )

    reference_by_variant: Dict[str, float] = {}

    for row in rows:

        if int(row["L"]) == int(args.reference_length):

            reference_by_variant[str(row["variant"])] = abs(float(row["grad_z_min_cost_mean_joint"]))

    ratio_by_length: Dict[int, float] = {}

    for L in lengths:

        same_rows = {str(row["variant"]): row for row in rows if int(row["L"]) == int(L)}

        g0 = abs(float(same_rows["joint_gamma0_same"]["grad_z_min_cost_mean_joint"]))

        g1 = abs(float(same_rows["joint_gamma1_same"]["grad_z_min_cost_mean_joint"]))

        ratio_by_length[int(L)] = g1 / max(g0, 1e-300)

    for row in rows:

        ref_grad = reference_by_variant[str(row["variant"])]

        row["min_cost_joint_grad_relative_to_reference"] = (

            abs(float(row["grad_z_min_cost_mean_joint"])) / max(ref_grad, 1e-300)

        )

        row["normalized_over_unnormalized_joint_grad"] = ratio_by_length[int(row["L"])]

    return rows



# -----------------------------------------------------------------------------

# Controlled optimization

# -----------------------------------------------------------------------------



def make_optimizer(
    edge_logits: torch.Tensor,
    args: argparse.Namespace,
    *,
    lr: Optional[float] = None,
) -> torch.optim.Optimizer:
    lr_value = float(args.lr) if lr is None else float(lr)
    if args.optimizer == "sgd":
        return torch.optim.SGD([edge_logits], lr=lr_value)
    if args.optimizer == "adam":
        return torch.optim.Adam(
            [edge_logits],
            lr=lr_value,
            betas=(float(args.beta1), float(args.beta2)),
            eps=float(args.adam_eps),
        )
    raise ValueError(f"Unknown optimizer: {args.optimizer}")



def threshold_metrics(

    gates: torch.Tensor,

    target_gates: torch.Tensor,

    threshold: float,

    q_edge_index: int,

) -> Dict[str, Any]:

    removed = gates < float(threshold)

    min_cost_mask = min_cost_edge_mask(target_gates, float(threshold))

    non_min_cost_mask = ~min_cost_mask

    removed_count = int(removed.sum().item())

    min_cost_removed_count = int((removed & min_cost_mask).sum().item())

    non_min_cost_removed_count = int((removed & non_min_cost_mask).sum().item())

    dag_success = removed_count >= 1

    min_cost_break = min_cost_removed_count >= 1

    optimal_single_break = removed_count == 1 and min_cost_break

    q_removed = bool(removed[int(q_edge_index)].item())

    path_mask = torch.ones_like(removed)

    path_mask[int(q_edge_index)] = False

    all_path_kept = not bool((removed & path_mask).any().item())

    # Minimum SHD to any target DAG formed by deleting exactly one min-cost edge.

    min_cost_target_shd = removed_count - 1 if min_cost_break else removed_count + 1

    return {

        "dag_success": bool(dag_success),

        "min_cost_break": bool(min_cost_break),

        "optimal_single_break": bool(optimal_single_break),

        "correct_break": bool(optimal_single_break),

        "removed_edge_count": int(removed_count),

        "min_cost_edge_count": int(min_cost_mask.sum().item()),

        "min_cost_removed_count": int(min_cost_removed_count),

        "non_min_cost_removed_count": int(non_min_cost_removed_count),

        "over_deletion": max(int(removed_count) - 1, 0),

        "q_edge_removed": bool(q_removed),

        "path_removed_count": int((removed & path_mask).sum().item()),

        "all_path_edges_kept": bool(all_path_kept),

        "min_cost_target_shd": int(min_cost_target_shd),

        # Backward-compatible aliases. They retain their original meaning only for q<rho.

        "weak_removed": bool(q_removed),

        "all_strong_kept": bool(all_path_kept),

        "target_chain_shd": int((removed & path_mask).sum().item()) + int(not q_removed),

    }



def optimize_variant(
    *,
    model: Any,
    ConfigClass: Any,
    problem: CycleProblem,
    variant: Variant,
    args: argparse.Namespace,
    protocol: SProtocol,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Optimize one variant under either fixed-s or warm-start s-continuation.

    The edge logits are initialized once and carried across all continuation
    stages. Optimizer state is reset at each stage, matching the outer-loop
    structure of the imported DAGMA solver. Only s changes across stages unless
    the user explicitly sets --schedule-mu-smnc-factor.
    """
    cfg = make_cfg(ConfigClass, args, gamma=variant.gamma, L=problem.L)
    edge_logits = initial_edge_logits(problem, tau_g=float(args.tau_g))

    first_correct_break: Optional[int] = None
    first_dag_break: Optional[int] = None
    first_min_cost_break: Optional[int] = None
    first_dag_break_stage: Optional[int] = None
    first_dag_break_s: Optional[float] = None
    first_min_cost_break_stage: Optional[int] = None
    first_min_cost_break_s: Optional[float] = None
    first_correct_break_stage: Optional[int] = None
    first_correct_break_s: Optional[float] = None

    trace: List[Dict[str, Any]] = []
    stage_rows: List[Dict[str, Any]] = []
    q_idx = int(problem.q_edge_index)
    path_mask = torch.ones(problem.L, device=problem.target_gates.device, dtype=torch.bool)
    path_mask[q_idx] = False
    min_cost_mask = min_cost_edge_mask(problem.target_gates, float(args.break_threshold))

    global_iteration = 0
    final_effective_s = float(protocol.s_values[-1])
    final_stage_mu_smnc = float(variant.mu_smnc)
    last_fit = last_ld = last_smnc = last_total = None

    def state_tensors() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        Z_eval = assemble_Z(problem, edge_logits)
        G_eval, A_eval = build_G_A(problem, Z_eval, tau_g=float(args.tau_g))
        gates_eval = G_eval[problem.edge_i, problem.edge_j]
        return Z_eval, G_eval, A_eval, gates_eval

    power_state: Optional[PowerIterationGradient] = None
    if str(variant.penalty) == "sdcd":
        with torch.no_grad():
            _, _, A_init, _ = state_tensors()
        power_state = PowerIterationGradient(
            d=int(problem.d),
            init_adj_mtx=A_init,
            n_iter=int(getattr(args, "sdcd_power_iters", 15)),
            eps=float(getattr(args, "sdcd_eps", 1e-6)),
        )

    def penalty_term(
        Z_current: torch.Tensor,
        A_current: torch.Tensor,
        *,
        advance: bool,
    ) -> torch.Tensor:
        """Dispatch the cycle-structure penalty: SMNC/raw (imported head) or SDCD
        (spectral radius via warm-started power iteration). ``advance=True`` is
        used only at real optimizer-step forward passes, matching one call to
        SDCD's ``compute_gradient`` per training step; diagnostic reads
        (entry/exit/trace logging) use ``advance=False`` so they do not consume
        extra warm-start power-iteration steps between real updates.
        """
        if str(variant.penalty) == "sdcd":
            assert power_state is not None
            if advance:
                return power_state.step_penalty(A_current)
            return power_state.peek_penalty(A_current)
        return smnc_outputs(model, Z_current, cfg)["loss"]

    def choose_effective_s(requested_s: float) -> Tuple[float, int]:
        nonlocal final_effective_s
        with torch.no_grad():
            _, _, A_eval, _ = state_tensors()
            effective_s = float(requested_s)
            adjustments = 0
            while not logdet_domain_valid(A_eval, effective_s):
                if str(args.schedule_domain_policy) == "error":
                    raise RuntimeError(
                        f"Outside DAGMA log-det domain at stage entry: protocol={protocol.name}, "
                        f"variant={variant.name}, L={problem.L}, requested_s={requested_s:g}."
                    )
                adjustments += 1
                if adjustments > int(args.max_s_adjustments):
                    raise RuntimeError(
                        f"Could not recover the log-det domain after {adjustments} s adjustments "
                        f"for protocol={protocol.name}, variant={variant.name}, L={problem.L}."
                    )
                effective_s += float(args.s_increase)
            final_effective_s = float(effective_s)
            return float(effective_s), int(adjustments)

    def gradient_snapshot(
        *,
        effective_s: float,
        stage_mu_smnc: float,
    ) -> Dict[str, float]:
        logits_var = edge_logits.detach().clone().requires_grad_(True)
        Z = assemble_Z(problem, logits_var)
        _, A = build_G_A(problem, Z, tau_g=float(args.tau_g))
        ld_loss = dagma_logdet(A, s=float(effective_s))
        smnc_loss = penalty_term(Z, A, advance=False)
        grad_ld = torch.autograd.grad(ld_loss, logits_var, retain_graph=True)[0]
        grad_smnc = torch.autograd.grad(smnc_loss, logits_var)[0]
        grad_joint = float(args.mu_logdet) * grad_ld + float(stage_mu_smnc) * grad_smnc
        return {
            "grad_z_q_edge_logdet": scalar(grad_ld[q_idx]),
            "grad_z_q_edge_smnc": scalar(grad_smnc[q_idx]),
            "grad_z_q_edge_joint": scalar(grad_joint[q_idx]),
            "grad_z_min_cost_mean_logdet": masked_mean(grad_ld, min_cost_mask),
            "grad_z_min_cost_mean_smnc": masked_mean(grad_smnc, min_cost_mask),
            "grad_z_min_cost_mean_joint": masked_mean(grad_joint, min_cost_mask),
            "grad_z_path_mean_joint": masked_mean(grad_joint, path_mask),
        }

    def evaluate_state(
        *,
        effective_s: float,
        stage_mu_smnc: float,
    ) -> Dict[str, Any]:
        with torch.no_grad():
            Z_eval, _, A_eval, gates = state_tensors()
            tm = threshold_metrics(
                gates,
                problem.target_gates,
                threshold=float(args.break_threshold),
                q_edge_index=q_idx,
            )
            fit_value = 0.5 * float(args.fidelity_weight) * (
                (gates - problem.target_gates) ** 2
            ).sum()
            ld_value = dagma_logdet(A_eval, s=float(effective_s))
            smnc_value = penalty_term(Z_eval, A_eval, advance=False)
            total_value = (
                fit_value
                + float(args.mu_logdet) * ld_value
                + float(stage_mu_smnc) * smnc_value
            )
            return {
                "gates": gates.detach().clone(),
                "fidelity_loss": scalar(fit_value),
                "logdet_loss": scalar(ld_value),
                "smnc_loss": scalar(smnc_value),
                "objective": scalar(total_value),
                **tm,
            }

    def update_first_breaks(
        *,
        tm: Mapping[str, Any],
        stage_index: int,
        effective_s: float,
    ) -> None:
        nonlocal first_correct_break, first_dag_break, first_min_cost_break
        nonlocal first_dag_break_stage, first_dag_break_s
        nonlocal first_min_cost_break_stage, first_min_cost_break_s
        nonlocal first_correct_break_stage, first_correct_break_s
        if first_dag_break is None and bool(tm["dag_success"]):
            first_dag_break = int(global_iteration)
            first_dag_break_stage = int(stage_index)
            first_dag_break_s = float(effective_s)
        if first_min_cost_break is None and bool(tm["min_cost_break"]):
            first_min_cost_break = int(global_iteration)
            first_min_cost_break_stage = int(stage_index)
            first_min_cost_break_s = float(effective_s)
        if first_correct_break is None and bool(tm["correct_break"]):
            first_correct_break = int(global_iteration)
            first_correct_break_stage = int(stage_index)
            first_correct_break_s = float(effective_s)

    def append_trace(
        *,
        stage_index: int,
        requested_s: float,
        effective_s: float,
        stage_iteration: int,
        stage_mu_smnc: float,
        lr_value: float,
        force: bool = False,
    ) -> None:
        state = evaluate_state(effective_s=effective_s, stage_mu_smnc=stage_mu_smnc)
        update_first_breaks(tm=state, stage_index=stage_index, effective_s=effective_s)
        if not (
            force
            or global_iteration == 0
            or stage_iteration == 0
            or stage_iteration % int(args.record_every) == 0
        ):
            return
        gates = state.pop("gates")
        trace.append(
            {
                "protocol": str(protocol.name),
                "s_values": ",".join(f"{value:g}" for value in protocol.s_values),
                "variant": variant.name,
                "calibration": variant.calibration,
                **problem_metadata(problem),
                "L": int(problem.L),
                "stage_index": int(stage_index),
                "stage_iteration": int(stage_iteration),
                "global_iteration": int(global_iteration),
                "iteration": int(global_iteration),
                "requested_s": float(requested_s),
                "effective_s": float(effective_s),
                "stage_mu_smnc": float(stage_mu_smnc),
                "lr": float(lr_value),
                "q_edge_gate": scalar(gates[q_idx]),
                "path_gate_mean": masked_mean(gates, path_mask),
                "path_gate_min": scalar(gates[path_mask].min()),
                "minimum_gate": scalar(gates.min()),
                "total_abs_change": scalar((gates - problem.target_gates).abs().sum()),
                "weak_gate": scalar(gates[q_idx]),
                "strong_gate_mean": masked_mean(gates, path_mask),
                "strong_gate_min": scalar(gates[path_mask].min()),
                **{key: value for key, value in state.items()},
            }
        )

    for stage_zero_index, requested_s in enumerate(protocol.s_values):
        stage_index = int(stage_zero_index) + 1
        effective_s, s_adjustments = choose_effective_s(float(requested_s))
        stage_mu_smnc = float(variant.mu_smnc) * (
            float(args.schedule_mu_smnc_factor) ** int(stage_zero_index)
        )
        final_stage_mu_smnc = float(stage_mu_smnc)
        stage_lr = float(args.lr)
        optimizer = make_optimizer(edge_logits, args, lr=stage_lr)

        entry_state = evaluate_state(
            effective_s=effective_s,
            stage_mu_smnc=stage_mu_smnc,
        )
        entry_gates = entry_state["gates"].detach().clone()
        entry_grad = gradient_snapshot(
            effective_s=effective_s,
            stage_mu_smnc=stage_mu_smnc,
        )
        append_trace(
            stage_index=stage_index,
            requested_s=float(requested_s),
            effective_s=effective_s,
            stage_iteration=0,
            stage_mu_smnc=stage_mu_smnc,
            lr_value=stage_lr,
            force=True,
        )

        accepted_stage_steps = 0
        stage_step_retries = 0
        while accepted_stage_steps < int(protocol.steps_per_stage):
            previous_logits = edge_logits.detach().clone()
            optimizer.zero_grad(set_to_none=True)
            Z = assemble_Z(problem, edge_logits)
            G, A = build_G_A(problem, Z, tau_g=float(args.tau_g))
            gates = G[problem.edge_i, problem.edge_j]
            fidelity = 0.5 * float(args.fidelity_weight) * (
                (gates - problem.target_gates) ** 2
            ).sum()
            ld_loss = dagma_logdet(A, s=float(effective_s))
            if float(stage_mu_smnc) != 0.0:
                smnc_loss = penalty_term(Z, A, advance=True)
            else:
                smnc_loss = edge_logits.sum() * 0.0
            objective = (
                fidelity
                + float(args.mu_logdet) * ld_loss
                + float(stage_mu_smnc) * smnc_loss
            )
            if not bool(torch.isfinite(objective).item()):
                raise FloatingPointError(
                    f"Non-finite objective for protocol={protocol.name}, variant={variant.name}, "
                    f"L={problem.L}, stage={stage_index}, step={accepted_stage_steps + 1}."
                )
            objective.backward()
            optimizer.step()
            with torch.no_grad():
                edge_logits.clamp_(min=float(args.z_min), max=float(args.z_max))
                _, _, A_after, _ = state_tensors()
                in_domain = logdet_domain_valid(A_after, effective_s)
            if not in_domain:
                with torch.no_grad():
                    edge_logits.copy_(previous_logits)
                stage_step_retries += 1
                if stage_step_retries > int(args.max_step_retries):
                    raise RuntimeError(
                        f"Exceeded --max-step-retries for protocol={protocol.name}, "
                        f"variant={variant.name}, L={problem.L}, stage={stage_index}."
                    )
                stage_lr *= float(args.lr_shrink)
                if stage_lr <= 0.0:
                    raise RuntimeError("Learning rate became non-positive during domain backtracking.")
                optimizer = make_optimizer(edge_logits, args, lr=stage_lr)
                continue

            accepted_stage_steps += 1
            global_iteration += 1
            last_fit = fidelity
            last_ld = ld_loss
            last_smnc = smnc_loss
            last_total = objective
            append_trace(
                stage_index=stage_index,
                requested_s=float(requested_s),
                effective_s=effective_s,
                stage_iteration=accepted_stage_steps,
                stage_mu_smnc=stage_mu_smnc,
                lr_value=stage_lr,
                force=(accepted_stage_steps == int(protocol.steps_per_stage)),
            )

        exit_state = evaluate_state(
            effective_s=effective_s,
            stage_mu_smnc=stage_mu_smnc,
        )
        exit_gates = exit_state.pop("gates")
        stage_rows.append(
            {
                "protocol": str(protocol.name),
                "s_values": ",".join(f"{value:g}" for value in protocol.s_values),
                "variant": variant.name,
                "calibration": variant.calibration,
                **problem_metadata(problem),
                "L": int(problem.L),
                "stage_index": int(stage_index),
                "requested_s": float(requested_s),
                "effective_s": float(effective_s),
                "s_adjustments": int(s_adjustments),
                "stage_step_retries": int(stage_step_retries),
                "steps_per_stage": int(protocol.steps_per_stage),
                "global_iteration_end": int(global_iteration),
                "stage_mu_smnc": float(stage_mu_smnc),
                "stage_lr_final": float(stage_lr),
                "q_edge_gate_entry": scalar(entry_gates[q_idx]),
                "q_edge_gate_exit": scalar(exit_gates[q_idx]),
                "minimum_gate_entry": scalar(entry_gates.min()),
                "minimum_gate_exit": scalar(exit_gates.min()),
                "path_gate_mean_entry": masked_mean(entry_gates, path_mask),
                "path_gate_mean_exit": masked_mean(exit_gates, path_mask),
                "fidelity_loss_entry": float(entry_state["fidelity_loss"]),
                "logdet_loss_entry": float(entry_state["logdet_loss"]),
                "smnc_loss_entry": float(entry_state["smnc_loss"]),
                "objective_entry": float(entry_state["objective"]),
                "fidelity_loss_exit": float(exit_state["fidelity_loss"]),
                "logdet_loss_exit": float(exit_state["logdet_loss"]),
                "smnc_loss_exit": float(exit_state["smnc_loss"]),
                "objective_exit": float(exit_state["objective"]),
                "dag_success_exit": bool(exit_state["dag_success"]),
                "min_cost_break_exit": bool(exit_state["min_cost_break"]),
                "optimal_single_break_exit": bool(exit_state["optimal_single_break"]),
                **{f"entry_{key}": value for key, value in entry_grad.items()},
            }
        )

    with torch.no_grad():
        Z_final, _, A_final, gates_final = state_tensors()
        final_threshold = threshold_metrics(
            gates_final,
            problem.target_gates,
            threshold=float(args.break_threshold),
            q_edge_index=q_idx,
        )
        smnc_final = penalty_term(Z_final, A_final, advance=False)
        ld_final = dagma_logdet(A_final, s=float(final_effective_s))
        fidelity_final = 0.5 * float(args.fidelity_weight) * (
            (gates_final - problem.target_gates) ** 2
        ).sum()
        objective_final = (
            fidelity_final
            + float(args.mu_logdet) * ld_final
            + float(final_stage_mu_smnc) * smnc_final
        )

        minimum_gate_value = gates_final.min()
        minimum_gate_mask = torch.isclose(
            gates_final,
            minimum_gate_value,
            rtol=1e-9,
            atol=1e-12,
        )
        minimum_gate_indices = [
            int(i)
            for i in torch.nonzero(minimum_gate_mask, as_tuple=False).flatten().cpu().tolist()
        ]
        minimum_gate_tie_count = len(minimum_gate_indices)
        min_index = minimum_gate_indices[0]
        q_edge_is_in_final_minimum_set = bool(minimum_gate_mask[q_idx].item())
        q_edge_is_unique_final_minimum = bool(
            q_edge_is_in_final_minimum_set and minimum_gate_tie_count == 1
        )

        removed_mask = gates_final < float(args.break_threshold)
        retained_mask = ~removed_mask
        deletion_costs = 0.5 * float(args.fidelity_weight) * (
            problem.target_gates - float(args.break_threshold)
        ).square()
        sorted_deletion_costs = torch.sort(deletion_costs).values
        retention_ratios = gates_final / problem.target_gates
        retained_ratio = masked_mean(retention_ratios, retained_mask)
        path_initial_mean = masked_mean(problem.target_gates, path_mask)
        path_final_mean = masked_mean(gates_final, path_mask)
        removed_indices = [
            int(i)
            for i in torch.nonzero(removed_mask, as_tuple=False).flatten().cpu().tolist()
        ]
        min_cost_indices = [
            int(i)
            for i in torch.nonzero(min_cost_mask, as_tuple=False).flatten().cpu().tolist()
        ]

        summary: Dict[str, Any] = {
            "protocol": str(protocol.name),
            "protocol_directory": s_protocol_dirname(protocol.name, protocol.s_values),
            "s_values": ",".join(f"{value:g}" for value in protocol.s_values),
            "num_s_stages": len(protocol.s_values),
            "steps_per_stage": int(protocol.steps_per_stage),
            "total_steps": int(global_iteration),
            "final_requested_s": float(protocol.s_values[-1]),
            "final_effective_s": float(final_effective_s),
            "final_stage_mu_smnc": float(final_stage_mu_smnc),
            "variant": variant.name,
            "calibration": variant.calibration,
            **problem_metadata(problem),
            "L": int(problem.L),
            "gamma": float(variant.gamma),
            "mu_logdet": float(args.mu_logdet),
            "mu_smnc": float(variant.mu_smnc),
            "optimizer": str(args.optimizer),
            "steps": int(global_iteration),
            "lr": float(args.lr),
            "q_edge_gate_initial": scalar(problem.target_gates[q_idx]),
            "q_edge_gate_final": scalar(gates_final[q_idx]),
            "q_edge_retention_ratio": scalar(retention_ratios[q_idx]),
            "path_gate_initial_mean": path_initial_mean,
            "path_gate_mean_final": path_final_mean,
            "path_gate_min_final": scalar(gates_final[path_mask].min()),
            "path_retention_ratio": path_final_mean / max(path_initial_mean, 1e-300),
            "retained_edge_mean_retention_ratio": retained_ratio,
            "minimum_gate_final": scalar(minimum_gate_value),
            "minimum_gate_edge_index": int(min_index),
            "minimum_gate_edge_indices": ";".join(str(i) for i in minimum_gate_indices),
            "minimum_gate_tie_count": int(minimum_gate_tie_count),
            "q_edge_is_final_minimum": bool(q_edge_is_in_final_minimum_set),
            "q_edge_is_in_final_minimum_set": bool(q_edge_is_in_final_minimum_set),
            "q_edge_is_unique_final_minimum": bool(q_edge_is_unique_final_minimum),
            "removed_edge_indices": ";".join(str(i) for i in removed_indices),
            "min_cost_edge_indices": ";".join(str(i) for i in min_cost_indices),
            "q_edge_fidelity_deletion_cost": scalar(deletion_costs[q_idx]),
            "path_min_fidelity_deletion_cost": scalar(deletion_costs[path_mask].min()),
            "minimum_fidelity_deletion_cost": scalar(sorted_deletion_costs[0]),
            "second_fidelity_deletion_cost": scalar(sorted_deletion_costs[1]),
            "fidelity_deletion_cost_gap": scalar(
                sorted_deletion_costs[1] - sorted_deletion_costs[0]
            ),
            "first_dag_break_iteration": first_dag_break,
            "first_dag_break_stage": first_dag_break_stage,
            "first_dag_break_s": first_dag_break_s,
            "first_min_cost_break_iteration": first_min_cost_break,
            "first_min_cost_break_stage": first_min_cost_break_stage,
            "first_min_cost_break_s": first_min_cost_break_s,
            "first_correct_break_iteration": first_correct_break,
            "first_correct_break_stage": first_correct_break_stage,
            "first_correct_break_s": first_correct_break_s,
            "fidelity_loss_final": scalar(fidelity_final),
            "logdet_loss_final": scalar(ld_final),
            "smnc_loss_final": scalar(smnc_final),
            "objective_final": scalar(objective_final),
            "gate_l2_change": scalar(torch.linalg.vector_norm(gates_final - problem.target_gates)),
            "gate_total_abs_change": scalar((gates_final - problem.target_gates).abs().sum()),
            "weak_gate_initial": scalar(problem.target_gates[q_idx]),
            "weak_gate_final": scalar(gates_final[q_idx]),
            "weak_retention_ratio": scalar(retention_ratios[q_idx]),
            "strong_gate_initial": path_initial_mean,
            "strong_gate_mean_final": path_final_mean,
            "strong_gate_min_final": scalar(gates_final[path_mask].min()),
            "strong_retention_ratio": path_final_mean / max(path_initial_mean, 1e-300),
            "weak_is_unique_minimum": bool(q_edge_is_unique_final_minimum),
            **final_threshold,
        }

    _ = (last_fit, last_ld, last_smnc, last_total)
    return summary, trace, stage_rows



# -----------------------------------------------------------------------------

# Numerical backend validation

# -----------------------------------------------------------------------------



def backend_check_rows(

    *,

    SolverClass: Any,

    ConfigClass: Any,

    args: argparse.Namespace,

    lengths: Sequence[int],

    strength_profiles: Sequence[Tuple[float, float]],

    device: torch.device,

) -> List[Dict[str, Any]]:

    if not bool(args.check_exact) or str(args.smnc_matmul_backend) == "exact":

        return []

    rows: List[Dict[str, Any]] = []

    for rho, q in strength_profiles:

        for L in lengths:

            problem = build_cycle_problem(

                d=int(args.d),

                L=int(L),

                rho=float(rho),

                q=float(q),

                device=device,

                dtype=torch.float64,

                z_diag=float(args.z_diag),

                q_position=str(args.q_position),

                approx_tol=float(args.approx_tol),

                seed=int(args.seed),

            )

            for gamma in (0.0, 1.0):

                values: Dict[str, Tuple[float, float]] = {}

                for backend in (str(args.smnc_matmul_backend), "exact"):

                    local_args = argparse.Namespace(**vars(args))

                    local_args.smnc_matmul_backend = backend

                    model = SolverClass(

                        d=int(args.d),

                        work_device=device,

                        dtype=torch.float64,

                        verbose=False,

                    )

                    configure_exact_candidate_mask(model, problem)

                    cfg = make_cfg(ConfigClass, local_args, gamma=gamma, L=int(L))

                    edge_logits = initial_edge_logits(problem, tau_g=float(args.tau_g))

                    Z = assemble_Z(problem, edge_logits)

                    smnc = smnc_outputs(model, Z, cfg)

                    grad = torch.autograd.grad(smnc["loss"], edge_logits)[0]

                    min_mask = min_cost_edge_mask(problem.target_gates, float(args.break_threshold))

                    values[backend] = (scalar(smnc["loss"]), masked_mean(grad, min_mask))

                tested_loss, tested_grad = values[str(args.smnc_matmul_backend)]

                exact_loss, exact_grad = values["exact"]

                rows.append(

                    {

                        **problem_metadata(problem),

                        "L": int(L),

                        "gamma": float(gamma),

                        "tested_backend": str(args.smnc_matmul_backend),

                        "tested_loss": tested_loss,

                        "exact_loss": exact_loss,

                        "loss_abs_error": abs(tested_loss - exact_loss),

                        "loss_rel_error": abs(tested_loss - exact_loss) / max(abs(exact_loss), 1e-300),

                        "tested_grad_z_min_cost_mean": tested_grad,

                        "exact_grad_z_min_cost_mean": exact_grad,

                        "grad_abs_error": abs(tested_grad - exact_grad),

                        "grad_rel_error": abs(tested_grad - exact_grad) / max(abs(exact_grad), 1e-300),

                        "dead_gradient_warning": bool(

                            abs(tested_grad) <= 1e-30 and abs(exact_grad) > 1e-20

                        ),

                    }

                )

    return rows



# -----------------------------------------------------------------------------

# Replicate aggregation

# -----------------------------------------------------------------------------



def aggregate_optimization_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:

    grouped: Dict[Tuple[float, float, str, int, str], List[Mapping[str, Any]]] = {}

    for row in rows:

        key = (

            float(row["rho"]),

            float(row["q"]),

            str(row["regime"]),

            int(row["L"]),

            str(row["variant"]),

        )

        grouped.setdefault(key, []).append(row)

    out: List[Dict[str, Any]] = []

    rate_fields = (

        "dag_success",

        "min_cost_break",

        "optimal_single_break",

        "q_edge_removed",

        "q_edge_is_in_final_minimum_set",

        "q_edge_is_unique_final_minimum",

    )

    mean_fields = (

        "q_edge_gate_final",

        "path_gate_mean_final",

        "path_retention_ratio",

        "retained_edge_mean_retention_ratio",

        "removed_edge_count",

        "non_min_cost_removed_count",

        "over_deletion",

        "gate_total_abs_change",

    )

    for (rho, q, regime, L, variant), group in sorted(grouped.items()):

        first = group[0]

        result: Dict[str, Any] = {

            "rho": rho,

            "q": q,

            "regime": regime,

            "L": L,

            "variant": variant,

            "gamma": float(first["gamma"]),

            "mu_logdet": float(first["mu_logdet"]),

            "mu_smnc": float(first["mu_smnc"]),

            "num_replicates": len(group),

        }

        for field in rate_fields:

            result[f"{field}_rate"] = float(np.mean([float(row[field]) for row in group]))

        for field in mean_fields:

            values = np.asarray([float(row[field]) for row in group], dtype=float)

            finite = values[np.isfinite(values)]

            result[f"{field}_mean"] = float(np.mean(finite)) if finite.size else float("nan")

            result[f"{field}_std"] = float(np.std(finite)) if finite.size else float("nan")

        out.append(result)

    return out



# -----------------------------------------------------------------------------

# Plotting

# -----------------------------------------------------------------------------



def plot_outputs(
    *,
    out_dir: Path,
    gradient_rows: Sequence[Mapping[str, Any]],
    optimization_rows: Sequence[Mapping[str, Any]],
    break_threshold: float,
    reference_length: int,
) -> List[str]:
    """Write one compact figure set per (rho, q) profile.

    Main optimization figures contain only the same-coefficient comparison:
    log-det only, gamma=0, and gamma=1.  The gradient-matched gamma=1 head is
    shown only in a separate calibration diagnostic unless its optimization was
    explicitly requested.
    """
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - environment dependent
        warnings.warn(f"Skipping plots because matplotlib could not be imported: {exc}")
        return []

    produced: List[str] = []
    plots_root = out_dir / "plots"
    plots_root.mkdir(parents=True, exist_ok=True)

    main_variants = [
        "logdet_only",
        "joint_gamma0_same",
        "joint_gamma1_same",
    ]
    calibration_variants = [
        "joint_gamma0_same",
        "joint_gamma1_matched",
    ]
    display_labels = {
        "logdet_only": "Log-det only",
        "joint_gamma0_same": r"Log-det + SMNC ($\gamma=0$)",
        "joint_gamma1_same": r"Log-det + SMNC ($\gamma=1$)",
        "joint_gamma1_matched": rf"$\gamma=1$ matched at $L={int(reference_length)}$",
    }

    profiles = sorted(
        {(float(r["rho"]), float(r["q"])) for r in gradient_rows},
        key=lambda pair: (pair[0], pair[1]),
    )

    def float_tag(value: float) -> str:
        text = f"{float(value):g}"
        return text.replace("-", "m").replace(".", "p").replace("+", "")

    def relative_name(path: Path) -> str:
        return str(path.relative_to(out_dir))

    def gradient_series(
        name: str,
        rho: float,
        q: float,
        field: str,
        *,
        absolute: bool = False,
    ) -> Tuple[List[int], List[float]]:
        rows = sorted(
            [
                r
                for r in gradient_rows
                if str(r["variant"]) == name
                and float(r["rho"]) == float(rho)
                and float(r["q"]) == float(q)
            ],
            key=lambda r: int(r["L"]),
        )
        x = [int(r["L"]) for r in rows]
        if absolute:
            y = [max(abs(float(r[field])), 1e-300) for r in rows]
        else:
            y = [float(r[field]) for r in rows]
        return x, y

    def optimization_series(
        name: str,
        rho: float,
        q: float,
        field: str,
    ) -> Tuple[List[int], List[float], List[float], int]:
        selected = [
            r
            for r in optimization_rows
            if str(r["variant"]) == name
            and float(r["rho"]) == float(rho)
            and float(r["q"]) == float(q)
        ]
        by_length: Dict[int, List[float]] = {}
        for row in selected:
            by_length.setdefault(int(row["L"]), []).append(float(row[field]))
        x = sorted(by_length)
        means = [float(np.mean(by_length[L])) for L in x]
        stds = [float(np.std(by_length[L])) for L in x]
        max_replicates = max((len(by_length[L]) for L in x), default=0)
        return x, means, stds, max_replicates

    def save_figure(fig: Any, profile_dir: Path, filename: str) -> None:
        path = profile_dir / filename
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
        produced.append(relative_name(path))

    for rho, q in profiles:
        profile_rows = [
            r
            for r in gradient_rows
            if float(r["rho"]) == float(rho) and float(r["q"]) == float(q)
        ]
        regime = str(profile_rows[0].get("regime", "")) if profile_rows else ""
        regime_label = {
            "q_lt_rho": r"$q<\rho$",
            "q_approx_lt_rho": r"$q\approx\rho$ with $q<\rho$",
            "q_eq_rho": r"$q=\rho$",
            "q_gt_rho": r"$q>\rho$",
        }.get(regime, regime)
        profile_title = rf"$\rho={rho:g}$, $q={q:g}$ ({regime_label})"
        profile_dir = plots_root / f"rho_{float_tag(rho)}_q_{float_tag(q)}"
        profile_dir.mkdir(parents=True, exist_ok=True)

        # 1. Same-coefficient initial joint gradients.
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        for name in main_variants:
            x, y = gradient_series(
                name,
                rho,
                q,
                "grad_z_min_cost_mean_joint",
                absolute=True,
            )
            if x:
                ax.plot(x, y, marker="o", label=display_labels[name])
        ax.set_yscale("log")
        ax.set_xlabel("Cycle length L")
        ax.set_ylabel(r"Initial mean $|\partial \mathcal{C}/\partial z|$ on $E_{\min}$")
        ax.set_title(f"Same-coefficient joint gradient\n{profile_title}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        save_figure(fig, profile_dir, "01_initial_joint_gradient.png")

        # 2. Gradient retained relative to the L=reference_length response.
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        for name in ("joint_gamma0_same", "joint_gamma1_same"):
            x, y = gradient_series(
                name,
                rho,
                q,
                "min_cost_joint_grad_relative_to_reference",
            )
            if x:
                ax.plot(x, [max(v, 1e-300) for v in y], marker="o", label=display_labels[name])
        ax.axhline(1.0, linestyle="--", linewidth=1.0, label=rf"reference $L={int(reference_length)}$")
        ax.set_yscale("log")
        ax.set_xlabel("Cycle length L")
        ax.set_ylabel(rf"Gradient retention relative to $L={int(reference_length)}$")
        ax.set_title(f"Length-scaling diagnostic\n{profile_title}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        save_figure(fig, profile_dir, "02_gradient_retention.png")

        # 3. Optional coefficient-matching diagnostic.  This is a gradient plot,
        # not a recommended optimization setting.
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        for name in calibration_variants:
            x, y = gradient_series(
                name,
                rho,
                q,
                "grad_z_min_cost_mean_joint",
                absolute=True,
            )
            if x:
                ax.plot(x, y, marker="o", label=display_labels[name])
        ax.set_yscale("log")
        ax.set_xlabel("Cycle length L")
        ax.set_ylabel(r"Calibrated mean $|\partial \mathcal{C}/\partial z|$ on $E_{\min}$")
        ax.set_title(f"Gradient matching at $L={int(reference_length)}$\n{profile_title}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
        save_figure(fig, profile_dir, "03_gradient_matching_diagnostic.png")

        optimization_variants = [
            name
            for name in main_variants
            if any(
                str(r["variant"]) == name
                and float(r["rho"]) == float(rho)
                and float(r["q"]) == float(q)
                for r in optimization_rows
            )
        ]
        if not optimization_variants:
            continue

        # 4. Final designated q-edge gate.
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        for name in optimization_variants:
            x, y, _, _ = optimization_series(name, rho, q, "q_edge_gate_final")
            if x:
                ax.plot(x, y, marker="o", label=display_labels[name])
        ax.axhline(float(break_threshold), linestyle="--", linewidth=1.0, label="break threshold")
        ax.set_xlabel("Cycle length L")
        ax.set_ylabel("Final designated q-edge gate")
        ax.set_title(f"Designated q-edge after optimization\n{profile_title}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        save_figure(fig, profile_dir, "04_final_q_edge_gate.png")

        # 5. Final minimum gate, which remains meaningful when q is not cheapest.
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        for name in optimization_variants:
            x, y, _, _ = optimization_series(name, rho, q, "minimum_gate_final")
            if x:
                ax.plot(x, y, marker="o", label=display_labels[name])
        ax.axhline(float(break_threshold), linestyle="--", linewidth=1.0, label="break threshold")
        ax.set_xlabel("Cycle length L")
        ax.set_ylabel("Final minimum cycle-edge gate")
        ax.set_title(f"Lowest-cost break candidate\n{profile_title}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        save_figure(fig, profile_dir, "05_final_minimum_gate.png")

        # 6. Preservation of edges that remain above threshold.
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        for name in optimization_variants:
            x, y, _, _ = optimization_series(
                name,
                rho,
                q,
                "retained_edge_mean_retention_ratio",
            )
            if x:
                ax.plot(x, y, marker="o", label=display_labels[name])
        ax.set_xlabel("Cycle length L")
        ax.set_ylabel("Mean retention ratio of retained edges")
        ax.set_title(f"Preservation of non-removed edges\n{profile_title}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        save_figure(fig, profile_dir, "06_retained_edge_ratio.png")

        for field, filename, base_ylabel, title in (
            ("dag_success", "07_dag_success.png", "DAG success", "Thresholded DAG success"),
            (
                "optimal_single_break",
                "08_optimal_single_break.png",
                "Optimal single break",
                "Single-edge break on the minimum-cost set",
            ),
        ):
            fig, ax = plt.subplots(figsize=(6.8, 4.6))
            replicate_count = 0
            for name in optimization_variants:
                x, y, _, nrep = optimization_series(name, rho, q, field)
                replicate_count = max(replicate_count, nrep)
                if x:
                    ax.plot(x, y, marker="o", label=display_labels[name])
            suffix = "rate" if replicate_count > 1 else "indicator"
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlabel("Cycle length L")
            ax.set_ylabel(f"{base_ylabel} {suffix}")
            ax.set_title(f"{title}\n{profile_title}")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            save_figure(fig, profile_dir, filename)

    return produced


# -----------------------------------------------------------------------------

# Main

# -----------------------------------------------------------------------------



def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(

        description="Controlled long-cycle experiment for joint DAGMA log-det + normalized/unnormalized SMNC."

    )

    parser.add_argument("--solver-file", type=Path, default=None)

    parser.add_argument("--out-dir", type=Path, default=Path("long_cycle_joint_probe_results"))

    parser.add_argument("--device", type=str, default="cpu")

    parser.add_argument("--seed", type=int, default=20260822)

    parser.add_argument("--threads", type=int, default=1)

    parser.add_argument("--d", type=int, default=32)

    parser.add_argument("--lengths", type=str, default="4,8,16,24,32")

    parser.add_argument("--rho", type=float, default=0.8)

    parser.add_argument("--q", type=float, default=0.2)

    parser.add_argument(

        "--rho-values",

        type=str,

        default=None,

        help="Optional comma-separated rho grid; overrides --rho.",

    )

    parser.add_argument(

        "--q-values",

        type=str,

        default=None,

        help="Optional comma-separated q grid; overrides --q.",

    )

    parser.add_argument(

        "--strength-pairs",

        type=str,

        default=None,

        help=(

            "Optional comma-separated rho:q pairs; overrides --rho/--q and their grids. "

            "Useful for a paired path-strength sweep."

        ),

    )

    parser.add_argument(

        "--q-position",

        choices=["closing", "early", "middle"],

        default="closing",

        help="Position of the designated q edge on the directed cycle.",

    )

    parser.add_argument(

        "--approx-tol",

        type=float,

        default=0.15,

        help="Absolute |q-rho| tolerance used only to label near-equal regimes.",

    )

    parser.add_argument(

        "--num-seeds",

        type=int,

        default=1,

        help="Optimization replicates. Use with --gate-perturbation for tied regimes.",

    )

    parser.add_argument(

        "--gate-perturbation",

        type=float,

        default=0.0,

        help="Uniform +/- perturbation applied to initial/target cycle gates per replicate.",

    )

    parser.add_argument("--reference-length", type=int, default=4)

    parser.add_argument("--break-threshold", type=float, default=0.1)

    parser.add_argument(
        "--s-protocol",
        choices=["fixed", "schedule", "both"],
        default="both",
        help="Run fixed s, warm-start s-continuation, or both in separate subdirectories.",
    )

    parser.add_argument(
        "--s",
        type=float,
        default=1.0,
        help="Fixed-s value and calibration-stage s (default: 1.0).",
    )

    parser.add_argument(
        "--s-schedule",
        type=str,
        default="1.0,0.9,0.8,0.7,0.6",
        help="Comma-separated warm-start continuation schedule.",
    )

    parser.add_argument(
        "--schedule-steps-per-stage",
        type=int,
        default=None,
        help="Accepted optimization steps per continuation stage; defaults to --steps.",
    )

    parser.add_argument(
        "--schedule-mu-smnc-factor",
        type=float,
        default=1.0,
        help=(
            "Optional multiplicative SMNC coefficient factor across continuation stages. "
            "Use 1.0 to isolate the effect of s; the imported full solver may use a separate outer schedule."
        ),
    )

    parser.add_argument(
        "--schedule-domain-policy",
        choices=["increase_s", "error"],
        default="increase_s",
        help="At a stage boundary, increase s until the current warm start is inside the log-det domain, or fail.",
    )

    parser.add_argument("--s-increase", type=float, default=0.1)
    parser.add_argument("--max-s-adjustments", type=int, default=30)
    parser.add_argument("--lr-shrink", type=float, default=0.5)
    parser.add_argument("--max-step-retries", type=int, default=20)

    parser.add_argument("--mu-logdet", type=float, default=1.0)

    parser.add_argument("--mu-smnc", type=float, default=10.0)

    parser.add_argument("--fidelity-weight", type=float, default=5.0)

    parser.add_argument("--optimizer", choices=["sgd", "adam"], default="sgd")

    parser.add_argument("--steps", type=int, default=500)

    parser.add_argument("--lr", type=float, default=0.2)

    parser.add_argument("--beta1", type=float, default=0.99)

    parser.add_argument("--beta2", type=float, default=0.999)

    parser.add_argument("--adam-eps", type=float, default=1e-8)

    parser.add_argument("--z-min", type=float, default=-30.0)

    parser.add_argument("--z-max", type=float, default=30.0)

    parser.add_argument("--record-every", type=int, default=25)

    parser.add_argument("--tau-g", type=float, default=1.0)

    parser.add_argument("--z-diag", type=float, default=-20.0)

    parser.add_argument("--smnc-tau", type=float, default=0.1)

    parser.add_argument("--smnc-scale-tau", type=float, default=0.1)

    parser.add_argument("--smnc-rounds", type=int, default=0)

    parser.add_argument("--rounds-mode", choices=["fixed_d", "min_cover"], default="fixed_d")

    parser.add_argument("--smnc-logit-clip", type=float, default=0.0)

    parser.add_argument("--head-dtype", choices=["float32", "float64"], default="float64")

    parser.add_argument(

        "--smnc-matmul-backend",

        choices=["stable_gemm", "exact", "legacy_clamp"],

        default="exact",

    )

    parser.add_argument(

        "--cycle-head",

        choices=["smnc_all", "smnc_final", "unnorm", "unnorm_final", "unnorm_all"],

        default="smnc_final",

    )

    parser.add_argument("--cycle-scales", type=str, default="all")

    parser.add_argument("--check-exact", action="store_true")

    parser.add_argument("--no-plots", action="store_true")

    parser.add_argument(
        "--run-matched-optimization",
        action="store_true",
        help=(
            "Also optimize the L-reference gradient-matched gamma=1 variant. "
            "By default it is retained only in gradient diagnostics because its "
            "large coefficient can over-delete edges."
        ),
    )

    return parser



def main() -> None:
    args = build_parser().parse_args()

    if int(args.threads) > 0:
        torch.set_num_threads(int(args.threads))
        try:
            torch.set_num_interop_threads(max(1, min(int(args.threads), 4)))
        except RuntimeError:
            pass

    set_all_seeds(int(args.seed))
    device = torch.device(str(args.device))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False.")

    lengths = sorted(set(parse_int_list(args.lengths)))
    if args.strength_pairs:
        strength_profiles = sorted(set(parse_strength_pairs(args.strength_pairs)))
    else:
        rho_values = (
            sorted(set(parse_float_list(args.rho_values)))
            if args.rho_values
            else [float(args.rho)]
        )
        q_values = (
            sorted(set(parse_float_list(args.q_values)))
            if args.q_values
            else [float(args.q)]
        )
        strength_profiles = [
            (float(rho), float(q)) for rho in rho_values for q in q_values
        ]

    schedule_values = tuple(parse_float_list(str(args.s_schedule)))
    if not schedule_values:
        raise ValueError("--s-schedule must contain at least one positive value.")
    if any(float(value) <= 0.0 for value in schedule_values):
        raise ValueError(f"All --s-schedule values must be positive; got {schedule_values}.")
    schedule_steps = (
        int(args.steps)
        if args.schedule_steps_per_stage is None
        else int(args.schedule_steps_per_stage)
    )
    if schedule_steps <= 0:
        raise ValueError("--schedule-steps-per-stage must be positive.")
    if float(args.schedule_mu_smnc_factor) < 0.0:
        raise ValueError("--schedule-mu-smnc-factor must be non-negative.")
    if float(args.s_increase) <= 0.0:
        raise ValueError("--s-increase must be positive.")
    if int(args.max_s_adjustments) < 0:
        raise ValueError("--max-s-adjustments must be non-negative.")
    if not (0.0 < float(args.lr_shrink) < 1.0):
        raise ValueError("--lr-shrink must lie in (0,1).")
    if int(args.max_step_retries) < 0:
        raise ValueError("--max-step-retries must be non-negative.")

    protocols: List[SProtocol] = []
    if str(args.s_protocol) in {"fixed", "both"}:
        protocols.append(
            SProtocol(
                name="fixed_s",
                s_values=(float(args.s),),
                steps_per_stage=int(args.steps),
            )
        )
    if str(args.s_protocol) in {"schedule", "both"}:
        protocols.append(
            SProtocol(
                name="s_continuation",
                s_values=tuple(float(value) for value in schedule_values),
                steps_per_stage=int(schedule_steps),
            )
        )

    if any(L > int(args.d) for L in lengths):
        raise ValueError(f"All cycle lengths must be <= d={args.d}; got {lengths}")
    if int(args.reference_length) not in lengths:
        raise ValueError("--reference-length must be included in --lengths.")
    if int(args.record_every) <= 0:
        raise ValueError("--record-every must be positive.")
    if int(args.num_seeds) <= 0:
        raise ValueError("--num-seeds must be positive.")
    if float(args.approx_tol) < 0.0:
        raise ValueError("--approx-tol must be non-negative.")
    if float(args.gate_perturbation) < 0.0:
        raise ValueError("--gate-perturbation must be non-negative.")

    for rho, q in strength_profiles:
        if not (0.0 < rho < 1.0 and 0.0 < q < 1.0):
            raise ValueError(
                f"Every rho and q must lie in (0,1); got rho={rho}, q={q}."
            )
        if min(rho, q) - float(args.gate_perturbation) <= float(args.break_threshold):
            raise ValueError(
                "Every perturbed initial edge must remain above --break-threshold; "
                f"got rho={rho}, q={q}, perturbation={args.gate_perturbation}, "
                f"threshold={args.break_threshold}."
            )

    if int(args.num_seeds) > 1 and float(args.gate_perturbation) == 0.0:
        warnings.warn(
            "Multiple seeds without gate perturbation repeat the same deterministic controlled problem. "
            "Use --gate-perturbation for symmetry-breaking runs."
        )
    if str(args.cycle_head) in {"unnorm", "unnorm_final", "unnorm_all"}:
        raise ValueError(
            "This probe compares gamma=0 with gamma=1 through the same normalized-head code path; "
            "use --cycle-head smnc_final (recommended) or smnc_all."
        )
    if str(args.cycle_head) != "smnc_final":
        warnings.warn(
            "The controlled final-scale protocol is defined with --cycle-head smnc_final."
        )
    if schedule_values[0] != float(args.s):
        warnings.warn(
            f"The gradient calibration uses --s={float(args.s):g}, while the continuation starts at "
            f"s={float(schedule_values[0]):g}. For direct comparability, use the same value."
        )

    module = load_solver_module(args.solver_file)
    SolverClass = getattr(module, "DagmaTorchLinearWGNewV2")
    ConfigClass = getattr(module, "DagmaWGNewV2Config")

    out_root = args.out_dir.expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # Calibration and static length-response diagnostics are evaluated once at
    # the reference barrier scale --s. The matched SMNC coefficient does not
    # depend on s because it matches the SMNC component itself.
    components_by_key: Dict[Tuple[float, float, int, float], Dict[str, Any]] = {}
    for rho, q in strength_profiles:
        for L in lengths:
            problem = build_cycle_problem(
                d=int(args.d),
                L=int(L),
                rho=float(rho),
                q=float(q),
                device=device,
                dtype=torch.float64,
                z_diag=float(args.z_diag),
                q_position=str(args.q_position),
                approx_tol=float(args.approx_tol),
                seed=int(args.seed),
            )
            for gamma in (0.0, 1.0):
                model = SolverClass(
                    d=int(args.d),
                    work_device=device,
                    dtype=torch.float64,
                    verbose=False,
                )
                configure_exact_candidate_mask(model, problem)
                comp = initial_gradient_components(
                    model=model,
                    ConfigClass=ConfigClass,
                    problem=problem,
                    args=args,
                    gamma=gamma,
                )
                components_by_key[
                    (float(rho), float(q), int(L), float(gamma))
                ] = comp

    ref = int(args.reference_length)
    variants_by_profile: Dict[Tuple[float, float], List[Variant]] = {}
    calibration_profiles: List[Dict[str, Any]] = []
    base_gradient_rows: List[Dict[str, Any]] = []
    for rho, q in strength_profiles:
        g0_ref = abs(
            float(
                components_by_key[(rho, q, ref, 0.0)][
                    "grad_z_min_cost_mean_smnc"
                ]
            )
        )
        g1_ref = abs(
            float(
                components_by_key[(rho, q, ref, 1.0)][
                    "grad_z_min_cost_mean_smnc"
                ]
            )
        )
        if g1_ref <= 1e-30:
            raise RuntimeError(
                "The normalized head has a zero reference gradient, so short-cycle matching is undefined "
                f"for rho={rho}, q={q}. Try float64 + exact."
            )
        match_factor = g0_ref / g1_ref
        variants = build_variants(
            base_mu_smnc=float(args.mu_smnc),
            match_factor=match_factor,
        )
        variants_by_profile[(rho, q)] = variants
        calibration_profiles.append(
            {
                "rho": rho,
                "q": q,
                "regime": strength_regime(rho, q, float(args.approx_tol)),
                "reference_length": ref,
                "calibration_s": float(args.s),
                "calibration_target": "minimum_cost_edge_set",
                "gamma0_reference_smnc_min_cost_gradient": g0_ref,
                "gamma1_reference_smnc_min_cost_gradient": g1_ref,
                "gamma1_match_factor": match_factor,
                "base_mu_smnc": float(args.mu_smnc),
                "matched_gamma1_mu_smnc": float(args.mu_smnc) * match_factor,
            }
        )
        base_gradient_rows.extend(
            make_gradient_rows(
                components_by_key=components_by_key,
                variants=variants,
                args=args,
                lengths=lengths,
                rho=rho,
                q=q,
            )
        )

    backend_rows = backend_check_rows(
        SolverClass=SolverClass,
        ConfigClass=ConfigClass,
        args=args,
        lengths=lengths,
        strength_profiles=strength_profiles,
        device=device,
    )
    if any(bool(row.get("dead_gradient_warning", False)) for row in backend_rows):
        warnings.warn(
            "The selected backend produced a zero SMNC gradient where the exact backend did not. "
            "Do not interpret that setting as a normalization failure."
        )

    calibration: Dict[str, Any] = {
        "reference_length": ref,
        "calibration_s": float(args.s),
        "calibration_target": "minimum_cost_edge_set",
        "profiles": calibration_profiles,
        "interpretation": (
            "For each nominal (rho,q) profile, the matched gamma=1 coefficient makes its initial "
            "mean SMNC gradient on the minimum-cost edge set equal to gamma=0 at the reference "
            "cycle length. For q<rho this set is the designated q edge; for tied or q>rho regimes "
            "the complete minimum-cost set is used. Coefficients are then frozen across L and s stages."
        ),
    }
    if len(calibration_profiles) == 1:
        calibration.update(calibration_profiles[0])

    protocol_manifest: List[Dict[str, Any]] = []
    for protocol in protocols:
        protocol_dir = out_root / s_protocol_dirname(protocol.name, protocol.s_values)
        protocol_dir.mkdir(parents=True, exist_ok=True)

        gradient_rows = [
            {
                **dict(row),
                "protocol": str(protocol.name),
                "protocol_s_values": ",".join(
                    f"{value:g}" for value in protocol.s_values
                ),
                "gradient_probe_scope": "initial_graph_at_calibration_s",
                "gradient_probe_s": float(args.s),
            }
            for row in base_gradient_rows
        ]
        write_csv(protocol_dir / "gradient_probe.csv", gradient_rows)
        write_csv(protocol_dir / "backend_check.csv", backend_rows)
        write_json(protocol_dir / "calibration.json", calibration)

        optimization_rows: List[Dict[str, Any]] = []
        trajectory_rows: List[Dict[str, Any]] = []
        stage_rows: List[Dict[str, Any]] = []

        for rho, q in strength_profiles:
            for L in lengths:
                for replicate in range(int(args.num_seeds)):
                    run_seed = int(args.seed) + int(replicate)
                    set_all_seeds(run_seed)
                    problem = build_cycle_problem(
                        d=int(args.d),
                        L=int(L),
                        rho=float(rho),
                        q=float(q),
                        device=device,
                        dtype=torch.float64,
                        z_diag=float(args.z_diag),
                        q_position=str(args.q_position),
                        approx_tol=float(args.approx_tol),
                        gate_perturbation=float(args.gate_perturbation),
                        seed=run_seed,
                        replicate=replicate,
                    )
                    for variant in variants_by_profile[(rho, q)]:
                        if (
                            variant.name == "joint_gamma1_matched"
                            and not bool(args.run_matched_optimization)
                        ):
                            continue
                        model = SolverClass(
                            d=int(args.d),
                            work_device=device,
                            dtype=torch.float64,
                            verbose=False,
                        )
                        configure_exact_candidate_mask(model, problem)
                        summary, trace, stages = optimize_variant(
                            model=model,
                            ConfigClass=ConfigClass,
                            problem=problem,
                            variant=variant,
                            args=args,
                            protocol=protocol,
                        )
                        optimization_rows.append(summary)
                        trajectory_rows.extend(trace)
                        stage_rows.extend(stages)
                        print(
                            f"[RESULT] protocol={protocol.name:<14s} "
                            f"rho={rho:.3g} q={q:.3g} L={L:>2d} seed={run_seed} "
                            f"variant={variant.name:<22s} q_edge={summary['q_edge_gate_final']:.6f} "
                            f"removed={summary['removed_edge_count']} "
                            f"dag={int(bool(summary['dag_success']))} "
                            f"optimal_single={int(bool(summary['optimal_single_break']))} "
                            f"final_s={summary['final_effective_s']:.3g}"
                        )

        write_csv(protocol_dir / "optimization_summary.csv", optimization_rows)
        optimization_aggregate_rows = aggregate_optimization_rows(optimization_rows)
        write_csv(
            protocol_dir / "optimization_aggregate.csv",
            optimization_aggregate_rows,
        )
        write_csv(protocol_dir / "trajectories.csv", trajectory_rows)
        write_csv(protocol_dir / "stage_summary.csv", stage_rows)

        plots: List[str] = []
        if not bool(args.no_plots):
            plots = plot_outputs(
                out_dir=protocol_dir,
                gradient_rows=gradient_rows,
                optimization_rows=optimization_rows,
                break_threshold=float(args.break_threshold),
                reference_length=int(args.reference_length),
            )

        run_payload = {
            "args": {
                key: (str(value) if isinstance(value, Path) else value)
                for key, value in vars(args).items()
            },
            "protocol": asdict(protocol),
            "protocol_directory": protocol_dir.name,
            "solver_file": (
                None
                if args.solver_file is None
                else str(args.solver_file.expanduser().resolve())
            ),
            "device": str(device),
            "torch_version": str(torch.__version__),
            "lengths": lengths,
            "strength_profiles": [
                {
                    "rho": rho,
                    "q": q,
                    "regime": strength_regime(
                        rho,
                        q,
                        float(args.approx_tol),
                    ),
                }
                for rho, q in strength_profiles
            ],
            "variants_by_profile": [
                {
                    "rho": rho,
                    "q": q,
                    "variants": [
                        asdict(v) for v in variants_by_profile[(rho, q)]
                    ],
                }
                for rho, q in strength_profiles
            ],
            "calibration": calibration,
            "plots": plots,
            "notes": {
                "continuation_semantics": (
                    "Edge logits are warm-started across s stages; optimizer state is reset at each stage."
                ),
                "coefficient_semantics": (
                    "By default mu_logdet, fidelity_weight, and mu_smnc are fixed across s stages. "
                    "Set --schedule-mu-smnc-factor only for a separate coefficient-schedule ablation."
                ),
            },
        }
        write_json(protocol_dir / "run_config.json", run_payload)
        protocol_manifest.append(
            {
                "name": protocol.name,
                "directory": protocol_dir.name,
                "s_values": list(protocol.s_values),
                "steps_per_stage": int(protocol.steps_per_stage),
                "total_nominal_steps": int(
                    len(protocol.s_values) * protocol.steps_per_stage
                ),
            }
        )
        print(f"[OUTPUT] {protocol_dir}")

    write_json(out_root / "calibration.json", calibration)
    write_json(
        out_root / "protocol_manifest.json",
        {
            "requested_s_protocol": str(args.s_protocol),
            "protocols": protocol_manifest,
            "calibration": calibration,
        },
    )
    print("\n[CALIBRATION]")
    print(json.dumps(calibration, indent=2))
    print(f"[OUTPUT_ROOT] {out_root}")



if __name__ == "__main__":

    main()
