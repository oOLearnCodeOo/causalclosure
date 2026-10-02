"""Replay nonlinear cfg_used on the original src solver; only change cycle/gamma.

Each variant is an independent process. No linear configuration, decoder change,
new closure backend, or fixed hyperparameter override is substituted. GPU/MPS
management is delegated to run_parallel_ablation; existing solvers stay untouched.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time
import traceback
import uuid
from dataclasses import asdict, fields
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VARIANTS = ("no_cycle", "closure_raw", "smnc")
CHANGES = {"no_cycle": {"mu_cycle": 0.0}, "closure_raw": {"smnc_gamma": 0.0}, "smnc": {}}
GROUP = re.compile(r"d(?P<d>\d+)_s0(?P<s0>\d+)_er(?P<er>\d+)_result")
KEYS = ("d", "s0", "er", "m")


def core_module():
    path = ROOT / "src" / "differentiable_nonlinear_newv2.py"
    if not path.is_file():
        raise FileNotFoundError("Expected CausalClosure/src/differentiable_nonlinear_newv2.py")
    sys.path.insert(0, str(path.parent))
    mod = importlib.import_module("differentiable_nonlinear_newv2")
    if Path(mod.__file__).resolve() != path.resolve():
        raise RuntimeError("Another nonlinear solver shadows CausalClosure/src")
    return mod


def canonical(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def derive_config(reference: dict[str, Any], variant: str):
    mod = core_module()
    expected = {f.name for f in fields(mod.DagmaNonlinearNewV2Config)}
    if set(reference) != expected:
        raise ValueError(f"Nonlinear cfg_used schema mismatch: missing={sorted(expected-set(reference))}; "
                         f"extra={sorted(set(reference)-expected)}. Do not use a linear reference.")
    canonical(reference)  # reject NaN/Inf in actual training settings, not optional metrics
    if variant not in VARIANTS:
        raise ValueError(f"Unknown nonlinear intervention: {variant}")
    # Historical mu_order may be nonzero even when no order cues were used.
    # Discovery verifies cue absence; preserve the original coefficient.
    if reference["barrier_on"] != "A":
        raise ValueError("Reference must use barrier_on=A")
    if reference["order_edge_detach"] is not False:
        raise ValueError("Detached closure has no training gradient; refusing this reference")
    if float(reference["smnc_gamma"]) != 1 or float(reference["mu_cycle"]) <= 0:
        raise ValueError("Reference must use gamma=1 and positive mu_cycle")
    for k in ("T", "warm_iter", "max_iter", "hidden", "decoder_depth", "checkpoint", "cycle_every"):
        v = reference[k]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"Reference {k} must be a positive integer")
    for k in ("lr", "smnc_tau", "smnc_scale_tau", "a_to_p_c"):
        if float(reference[k]) <= 0:
            raise ValueError(f"Reference {k} must be positive")
    # hard_forbid=True is intentionally preserved. It is inert when fit receives
    # no cues, which discovery verifies explicitly from the reference metadata.
    cfg = mod.DagmaNonlinearNewV2Config(**{**reference, **CHANGES[variant]})
    used = canonical(asdict(cfg))
    changed = sorted(k for k in reference if canonical(reference[k]) != used[k])
    if set(changed) != set(CHANGES[variant]):
        raise RuntimeError(f"Unexpected configuration changes: {changed}")
    return cfg, used, changed


def finite_metrics(value: Any) -> dict[str, Any]:
    """Historical JSON includes NaN for unavailable cue metrics; keep that null."""
    if not isinstance(value, dict):
        raise ValueError("Reference raw/topk metrics must be objects")
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
            for k, v in value.items()}


def discover(args: argparse.Namespace) -> list[dict[str, Any]]:
    from run_smnc_linear_ablation import digest_file
    tasks, seen = [], set()
    for path in sorted(args.reference_root.resolve().rglob("metrics.json")):
        group = GROUP.fullmatch(path.parent.parent.name)
        mid = re.fullmatch(r"m=(\d+)", path.parent.name)
        if group is None or mid is None:
            continue
        key = tuple(int(group[k]) for k in KEYS[:-1]) + (int(mid[1]),)
        d, s0, er, m = key
        if any(v is not None and x not in v for v, x in
               ((args.dims, d), (args.ers, er), (args.seeds, m))):
            continue
        if key in seen:
            raise ValueError(f"Duplicate reference {key}; select ONE normalized experiment/policy folder")
        payload = json.loads(path.read_text())
        if tuple(int(payload[k]) for k in KEYS) != key:
            raise ValueError(f"Reference path/JSON identity mismatch: {path}")
        if payload.get("status", "success") not in ("success", "completed"):
            raise ValueError(f"Reference did not succeed: {path}")
        if payload.get("used_order") is not False or payload.get("order_mode") != "none":
            raise ValueError(f"Reference must explicitly record used_order=false, order_mode=none: {path}")
        # Historical no-order runs may retain dataset_order_mode="legacy" in
        # metadata. The original runner ignores legacy cues when order_mode is
        # "none"; still reject any evidence that a cue was actually used.
        if (payload.get("dataset_order_mode") not in ("none", "legacy")
                or payload.get("order_source", "none") != "none"
                or payload.get("order_value") is not None
                or payload.get("ord_stats") not in (None, {})):
            raise ValueError(f"Reference contains order/cue metadata: {path}")
        reference = payload.get("cfg_used")
        if not isinstance(reference, dict):
            raise ValueError(f"Missing cfg_used: {path}")
        derive_config(reference, "smnc")
        data = Path(payload["dataset_path"]).expanduser()
        if not data.is_absolute() or not data.is_file():
            raise FileNotFoundError(f"Reference dataset_path must be an existing absolute file: {data}")
        if d < 2 or s0 < 0 or s0 > d * (d - 1) // 2:
            raise ValueError(f"Invalid reference graph identifiers: {key}")
        seed = payload["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError(f"Invalid original seed: {path}")
        raw = finite_metrics(payload["raw"])
        for name in ("shd_directed_edgewise", "f1_dir"):
            if not isinstance(raw.get(name), (float, int)) or not math.isfinite(raw[name]):
                raise ValueError(f"Reference missing finite {name}: {path}")
        tasks.append(dict(d=d, s0=s0, er=er, m=m, seed=seed, path=str(data.resolve()),
                          dataset_seed=payload.get("dataset_seed"), cfg_reference=reference,
                          reference_path=str(path.resolve()), reference_sha256=digest_file(path),
                          reference_raw=raw, reference_topk=finite_metrics(payload.get("topk", {}))))
        seen.add(key)
    tasks.sort(key=lambda t: tuple(t[k] for k in KEYS))
    if args.limit is not None:
        tasks = tasks[:args.limit]
    if not tasks:
        raise ValueError("No matching nonlinear reference metrics; check --reference-root")
    return tasks


def state_hash(state: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        t = tensor.detach().cpu().contiguous()
        h.update(json.dumps([name, str(t.dtype), list(t.shape)]).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def fit_one(x, cfg):
    """Call the unmodified original fit; instrument initialization and attempts."""
    mod = core_module()
    class Audited(mod.DagmaTorchNonlinearWGNewV2):
        def _init_decoder(self, config):
            super()._init_decoder(config)
            self.initial_state = {k: v.detach().cpu().clone() for k, v in self.decoder.state_dict().items()}

        def minimize(self, *args, **kwargs):
            retry = self.retry
            if retry >= 64:
                raise RuntimeError("Reference solver exceeded 64 attempts in an outer stage")
            row = dict(stage=self.stage, retry=retry, mu=float(kwargs["mu"]),
                       mu_cycle=float(kwargs["mu_cycle"]), s=float(kwargs["s"]),
                       lr_start=float(kwargs["lr"]), max_iter=int(kwargs["max_iter"]),
                       lr_decay=bool(kwargs["lr_decay"]))
            try:
                ok = super().minimize(*args, **kwargs)
            except Exception as exc:
                self.attempts.append({**row, "success": False, "error": repr(exc)})
                raise
            self.attempts.append({**row, "success": bool(ok)})
            if ok:
                self.stage += 1
                self.retry = 0
            else:
                self.retry += 1
            return ok
    model = Audited(x.shape[1], device=x.device, dtype=x.dtype, verbose=bool(cfg.verbose))
    model.stage, model.retry, model.attempts = 1, 0, []
    try:
        returned = model.fit(x, cfg, order_O=None, order_M=None)
        if sum(a["success"] for a in model.attempts) != int(cfg.T):
            raise RuntimeError("Reference nonlinear solver did not complete all outer stages")
    except Exception as exc:
        exc.replay_attempts = model.attempts
        raise
    return model, returned


def paths(root: Path, task: dict[str, Any], variant: str) -> Path:
    return root / variant / f"d{task['d']}_s0{task['s0']}_er{task['er']}_result" / f"m={task['m']}"


def run_variant(plan: dict[str, Any], variant: str, root: Path) -> None:
    import numpy as np
    import torch
    from run_smnc_linear_ablation import digest_file, evaluate, fingerprint, json_write, load_dataset
    # Historical runner leaves the global default at float32. fc2 is sampled
    # in that dtype then cast to float64 by the original decoder. Changing the
    # global default changes the seeded network, even though training is float64.
    torch.set_default_dtype(getattr(torch, plan["initialization_dtype"]))
    torch.set_num_threads(plan["threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    experiment = fingerprint(plan)
    for task in plan["datasets"]:
        cfg, used, changed = derive_config(task["cfg_reference"], variant)
        folder = paths(root, task, variant)
        folder.mkdir(parents=True, exist_ok=True)
        mp, rp = folder / "metrics.json", folder / "result.pt"
        if mp.exists():
            old = json.loads(mp.read_text())
            if old.get("experiment_id") != experiment or old.get("cfg_used") != used:
                raise RuntimeError(f"Incompatible existing result: {mp}")
            if old.get("status") == "success":
                if not rp.is_file() or digest_file(rp) != old.get("result_sha256"):
                    raise RuntimeError(f"Missing/corrupt result: {rp}")
                print(f"SKIP {variant} {tuple(task[k] for k in KEYS)}", flush=True)
                continue
        record = {k: task[k] for k in (*KEYS, "seed")}
        record.update(variant=variant, status="failed", experiment_id=experiment,
                      cfg_reference=task["cfg_reference"], cfg_used=used, changed_cfg_fields=changed,
                      reference_path=task["reference_path"], reference_sha256=task["reference_sha256"],
                      dataset_path=task["path"], dataset_sha256=task["sha256"])
        model = None
        try:
            if digest_file(Path(task["path"])) != task["sha256"]:
                raise RuntimeError("Dataset changed after the replay plan was frozen")
            x, truth = load_dataset(task, plan["trust_pickle"])
            if task["dataset_seed"] is not None:
                obj = torch.load(task["path"], map_location="cpu", weights_only=not plan["trust_pickle"])
                if int(obj.get("seed", task["seed"])) != int(task["dataset_seed"]):
                    raise ValueError("Dataset seed differs from the reference")
                del obj
            x = x.to(plan["device"])
            random.seed(task["seed"])
            np.random.seed(task["seed"])
            torch.manual_seed(task["seed"])
            if x.is_cuda:
                torch.cuda.manual_seed_all(task["seed"])
                torch.cuda.synchronize()
            started = time.perf_counter()
            with (folder / "train.log").open("w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                model, thresholded = fit_one(x, cfg)
            if x.is_cuda:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if not all(bool(torch.isfinite(p).all()) for p in model.decoder.parameters()):
                raise FloatingPointError("Nonfinite final nonlinear decoder")
            # Keep the original sqrt epsilon/self-loop handling. Do not change
            # the historical estimator while calling this a config-only replay.
            a = model.W_mag_est.detach()
            raw, topk, ar, at = evaluate(a, truth, float(cfg.w_threshold), int(task["s0"]))
            if not np.array_equal(ar, thresholded.detach().cpu().numpy()):
                raise RuntimeError("Exported thresholded adjacency differs from the original solver")
            _, topk_thr, _, att = evaluate(thresholded, truth, 0., int(task["s0"]))
            ihash = state_hash(model.initial_state)
            payload = dict(A_continuous=a.cpu(), A_thresholded=thresholded.detach().cpu(),
                           A_topk=torch.tensor(at), A_topk_after_threshold=torch.tensor(att),
                           model_state={k: v.detach().cpu().clone() for k, v in model.decoder.state_dict().items()},
                           initial_state=model.initial_state, initial_state_sha256=ihash,
                           cfg_reference=task["cfg_reference"], cfg_used=used,
                           changed_cfg_fields=changed, experiment_id=experiment, attempts=model.attempts)
            tmp = rp.with_suffix(".tmp")
            torch.save(payload, tmp)
            tmp.replace(rp)
            record.update(status="success", raw=raw, topk=topk, topk_after_threshold=topk_thr,
                          runtime_seconds=elapsed, initial_state_sha256=ihash,
                          attempts=model.attempts, result_sha256=digest_file(rp))
            json_write(mp, record)
            print(f"DONE {variant} {tuple(task[k] for k in KEYS)} changes={changed} "
                  f"dSHD={raw['shd_directed_edgewise']}", flush=True)
        except Exception as exc:
            record.update(error=repr(exc), traceback=traceback.format_exc(),
                          attempts=getattr(model, "attempts", getattr(exc, "replay_attempts", [])))
            json_write(mp, record)
            raise


def summarize(root: Path, plan: dict[str, Any]) -> None:
    """Only current successful runs form pairs; historical metrics stay labeled."""
    import numpy as np
    from run_smnc_linear_ablation import digest_file, fingerprint, json_write, write_csv
    records, comparisons, counts, groups = [], [], [], {}
    experiment = fingerprint(plan)
    index = {}
    for task in plan["datasets"]:
        key = tuple(task[k] for k in KEYS)
        for variant in plan["variants"]:
            mp = paths(root, task, variant) / "metrics.json"
            r = json.loads(mp.read_text()) if mp.is_file() else None
            if r is not None and r.get("experiment_id") != experiment:
                raise RuntimeError(f"Foreign result in output directory: {mp}")
            state = r["status"] if r else "pending"
            if state == "success":
                rp = mp.with_name("result.pt")
                if not rp.is_file() or digest_file(rp) != r.get("result_sha256"):
                    raise RuntimeError(f"Cannot summarize a missing/corrupt result: {rp}")
            if state not in ("success", "failed", "pending"):
                raise ValueError(f"Invalid run status: {state}")
            counts.append(dict(zip(KEYS, key), variant=variant, status=state))
            if state != "success":
                continue
            index[key, variant] = r
            comparisons.append(dict(zip(KEYS, key), variant=variant,
                reference_label="historical_normalized_not_rerun", view="raw",
                dshd_improvement=task["reference_raw"]["shd_directed_edgewise"]-r["raw"]["shd_directed_edgewise"],
                f1_improvement=r["raw"]["f1_dir"]-task["reference_raw"]["f1_dir"]))
            for view in ("raw", "topk", "topk_after_threshold"):
                row = dict(zip(KEYS, key), variant=variant, view=view, **r[view], runtime_seconds=r["runtime_seconds"])
                records.append(row)
                groups.setdefault((*key[:3], variant, view), []).append(row)
    summary = []
    for key, group in sorted(groups.items()):
        row = dict(zip(("d", "s0", "er", "variant", "view"), key), n=len(group))
        for metric in ("shd_directed_edgewise", "f1_dir", "is_dag", "runtime_seconds"):
            v = np.array([r[metric] for r in group], dtype=float)
            row[metric+"_mean"] = float(v.mean())
            row[metric+"_std"] = float(v.std(ddof=1)) if len(v)>1 else None
        summary.append(row)
    pairs = []
    for task in plan["datasets"]:
        key = tuple(task[k] for k in KEYS)
        for left, right in (("no_cycle", "closure_raw"), ("closure_raw", "smnc")):
            a, b = index.get((key, left)), index.get((key, right))
            if a is None or b is None:
                continue
            if a["initial_state_sha256"] != b["initial_state_sha256"]:
                raise RuntimeError(f"Mismatched initial network weights for {key}")
            for view in ("raw", "topk", "topk_after_threshold"):
                pairs.append(dict(zip(KEYS,key), before=left, after=right, view=view,
                    dshd_improvement=a[view]["shd_directed_edgewise"]-b[view]["shd_directed_edgewise"],
                    f1_improvement=b[view]["f1_dir"]-a[view]["f1_dir"]))
    paired_summary = []
    states = {(tuple(c[k] for k in KEYS), c["variant"]): c["status"] for c in counts}
    for left, right in (("no_cycle", "closure_raw"), ("closure_raw", "smnc")):
        if not {left, right} <= set(plan["variants"]):
            continue
        for group in sorted({tuple(t[k] for k in KEYS[:-1]) for t in plan["datasets"]}):
            keys = [tuple(t[k] for k in KEYS) for t in plan["datasets"]
                    if tuple(t[k] for k in KEYS[:-1]) == group]
            nfailed = sum("failed" in (states[k,left], states[k,right]) for k in keys)
            npending = sum("pending" in (states[k,left], states[k,right]) and
                           "failed" not in (states[k,left], states[k,right]) for k in keys)
            for view in ("raw", "topk", "topk_after_threshold"):
                rows = [p for p in pairs if tuple(p[k] for k in KEYS[:-1]) == group and
                        (p["before"],p["after"],p["view"]) == (left,right,view)]
                row = dict(zip(KEYS[:-1],group), before=left, after=right, view=view,
                           n_expected=len(keys), n_paired=len(rows), n_failed_pair=nfailed,
                           n_pending_pair=npending)
                for metric in ("dshd_improvement", "f1_improvement"):
                    v = np.array([r[metric] for r in rows], dtype=float)
                    row[metric+"_mean"] = float(v.mean()) if len(v) else None
                    row[metric+"_std"] = float(v.std(ddof=1)) if len(v)>1 else None
                paired_summary.append(row)
    for name, rows in (("per_run", records), ("summary", summary), ("counts", counts),
                       ("paired_differences", pairs), ("paired_summary", paired_summary),
                       ("reference_comparison", comparisons)):
        write_csv(root / (name+".csv"), rows)
    json_write(root/"run_status.json", {s: sum(c["status"]==s for c in counts) for s in ("success","failed","pending")})


def worker(spec_path: Path) -> None:
    import torch
    from run_smnc_linear_ablation import json_write
    spec = json.loads(spec_path.read_text())
    plan = json.loads(Path(spec["plan"]).read_text())
    def stop(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    ready = dict(pid=os.getpid(), mps_verified=False)
    try:
        if plan["device"] == "cuda":
            if torch.cuda.device_count() != 1:
                raise RuntimeError("Exactly one visible allocated GPU is required")
            torch.ones(1, device="cuda").add_(1)
            torch.cuda.synchronize()
            ready["gpu_name"] = torch.cuda.get_device_name(0)
            if plan["mps"] != "off":
                from run_parallel_ablation import verify_membership
                ready["server_pid"] = verify_membership(spec["control"], dict(os.environ), os.getpid())
                ready["mps_verified"] = True
        json_write(Path(spec["ready"]), ready)
        deadline = time.monotonic()+spec["startup_timeout"]
        while not Path(spec["start"]).exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("Replay startup barrier timed out")
            time.sleep(.05)
        run_variant(plan, spec["variant"], Path(spec["out_root"]))
    finally:
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--reference-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=["no_cycle", "closure_raw"])
    for name in ("dims", "ers", "seeds"):
        p.add_argument("--"+name, nargs="+", type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--initialization-dtype", choices=("float32", "float64"), default="float32",
                   help="Global dtype during original decoder initialization; backbone remains float64")
    p.add_argument("--mps", choices=("off", "on", "existing"), default="off")
    p.add_argument("--mps-control", default="nvidia-cuda-mps-control")
    p.add_argument("--mps-pipe-dir")
    p.add_argument("--active-thread-percentage", type=int)
    p.add_argument("--startup-timeout", type=float, default=120.)
    p.add_argument("--shutdown-timeout", type=float, default=30.)
    for name in ("dry-run", "resume", "trust-pickle", "exclusive-gpu"):
        p.add_argument("--"+name, action="store_true")
    a = p.parse_args(argv)
    if a.threads < 1 or len(a.variants) != len(set(a.variants)) or (a.limit is not None and a.limit < 1):
        p.error("Invalid threads/limit/duplicate variants")
    if not all(math.isfinite(t) and t>0 for t in (a.startup_timeout, a.shutdown_timeout)):
        p.error("Timeouts must be positive and finite")
    if a.mps != "off" and a.device != "cuda":
        p.error("MPS requires CUDA")
    if a.mps == "on" and not a.exclusive_gpu:
        p.error("--mps on requires --exclusive-gpu and site permission")
    if a.mps_pipe_dir and a.mps != "existing":
        p.error("--mps-pipe-dir requires --mps existing")
    if a.active_thread_percentage is not None and (a.mps=="off" or not 1<=a.active_thread_percentage<=100):
        p.error("Thread cap requires MPS and a value in 1..100")
    if not a.reference_root.is_dir():
        p.error("Reference root does not exist")
    # Never overwrite a reference tree or accidentally discover our own output.
    ref, out = a.reference_root.resolve(), a.out_dir.resolve()
    if ref == out or ref in out.parents or out in ref.parents:
        p.error("Reference and output directories must be separate, non-nested trees")
    return a


def launch(args, root: Path, plan: dict[str, Any]) -> int:
    from run_smnc_linear_ablation import json_write
    session = root/"launches"/uuid.uuid4().hex[:12]
    session.mkdir(parents=True)
    manager, procs, logs = None, [], []
    status = dict(state="starting", mps=args.mps, tasks={}, concurrent_runtime=True)
    cancelled = [0]
    def interrupt(signum, _frame):
        cancelled[0] = signum
    previous = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    started, training_started, code = time.monotonic(), None, 1
    try:
        env = dict(os.environ)
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[key] = str(args.threads)
        if args.device == "cuda":
            from run_parallel_ablation import MpsSession
            manager = MpsSession(args, session)
            env = manager.open()
            status["mps_session"] = manager.info
        for variant in args.variants:
            if cancelled[0]:
                raise InterruptedError("Interrupted during startup")
            spec = dict(plan=str(root/"manifest.json"), variant=variant, out_root=str(root),
                        ready=str(session/f"{variant}.ready.json"), start=str(session/"start"),
                        startup_timeout=args.startup_timeout, control=manager.executable if manager else None)
            sp = session/f"{variant}.spec.json"
            json_write(sp, spec)
            log = (session/f"{variant}.log").open("w")
            logs.append(log)
            proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "_worker", str(sp)],
                                    env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            procs.append(proc)
            status["tasks"][variant] = dict(pid=proc.pid, log=str(session/f"{variant}.log"))
        deadline = time.monotonic()+args.startup_timeout
        while True:
            if cancelled[0] or any(p.poll() is not None for p in procs) or time.monotonic()>deadline:
                raise RuntimeError(f"Worker startup failed; inspect {session}")
            if all((session/f"{v}.ready.json").exists() for v in args.variants):
                break
            time.sleep(.1)
        for v in args.variants:
            status["tasks"][v]["preflight"] = json.loads((session/f"{v}.ready.json").read_text())
        (session/"start").touch()
        training_started = time.monotonic()
        status["state"] = "running"
        json_write(root/"parallel_status.json", status)
        print(f"Started {args.variants}. Logs: {session}", flush=True)
        while any(p.poll() is None for p in procs):
            if cancelled[0]:
                raise InterruptedError("Interrupted during training")
            time.sleep(.2)
        code = int(any(p.returncode != 0 for p in procs))
        status["state"] = "success" if code == 0 else "failed"
    except Exception as exc:
        status.update(state="cancelled" if cancelled[0] else "failed", error=repr(exc))
        code = 128+cancelled[0] if cancelled[0] else 1
        print(f"Replay failed: {exc}", file=sys.stderr)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        deadline = time.monotonic()+args.shutdown_timeout
        while any(p.poll() is None for p in procs) and time.monotonic()<deadline:
            time.sleep(.1)
        status["forced_kills"] = []
        for v, proc in zip(args.variants, procs):
            if proc.poll() is None:
                proc.kill()
                status["forced_kills"].append(proc.pid)
            proc.wait()
            status["tasks"][v]["returncode"] = proc.returncode
        if status["forced_kills"]:
            status["warning"] = "Forced MPS client termination can affect other clients; inspect server logs"
        finished = time.monotonic()
        for log in logs:
            log.close()
        if manager is not None:
            try:
                manager.close()  # only closes controllers it owns, after clients exit
            except Exception as exc:
                status.update(state="cleanup_failed", cleanup_error=repr(exc))
                code = 1
        try:
            summarize(root, plan)
        except Exception as exc:
            status.update(state="summary_failed", summary_error=repr(exc))
            code = 1
        status["wall_seconds"] = time.monotonic()-started
        status["training_wall_seconds"] = None if training_started is None else finished-training_started
        json_write(session/"status.json", status)
        json_write(root/"parallel_status.json", status)
        for s, handler in previous.items():
            signal.signal(s, handler)
    return code


def main(argv=None) -> int:
    args = parse(argv)
    from run_smnc_linear_ablation import digest_file, json_write
    tasks = discover(args)
    print(f"{len(tasks)} nonlinear reference datasets x {len(args.variants)} variants = {len(tasks)*len(args.variants)} fits")
    for t in tasks:
        c = t["cfg_reference"]
        print(json.dumps(dict(zip(KEYS, (t[k] for k in KEYS)), seed=t["seed"],
              config={k: c[k] for k in ("hidden", "lambda_A_l1", "lambda_dec_l2", "mu_init", "mu_cycle",
                                       "cycle_scales", "head_dtype", "smnc_logit_clip")},
              changes={v: derive_config(c,v)[2] for v in args.variants})))
    if args.dry_run:
        return 0
    import numpy as np
    import torch
    sources = [Path(__file__).resolve(), Path(core_module().__file__),
               HERE/"run_smnc_linear_ablation.py", HERE/"smnc_linear_ablation.py"]
    if args.device == "cuda":
        sources.append(HERE/"run_parallel_ablation.py")
    plan = canonical(dict(kind="nonlinear_per_reference_cfg_v1", reference_root=str(args.reference_root.resolve()),
        variants=args.variants, device=args.device, threads=args.threads, mps=args.mps,
        initialization_dtype=args.initialization_dtype,
        active_thread_percentage=args.active_thread_percentage, inherited_cap=os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"),
        trust_pickle=args.trust_pickle, environment=dict(torch=str(torch.__version__), numpy=np.__version__,
                                                       python=sys.version, cuda=torch.version.cuda, tf32=False, backbone="float64"),
        sources={str(s.relative_to(ROOT)): digest_file(s) for s in sources},
        datasets=[{**t, "sha256": digest_file(Path(t["path"]))} for t in tasks]))
    root = args.out_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Keep flock inode on disk; removing it would permit a second lock inode.
    with (root/".reference_replay.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another nonlinear replay owns this output directory") from exc
        mp = root/"manifest.json"
        if mp.exists():
            if not args.resume or json.loads(mp.read_text()) != plan:
                raise RuntimeError("Use a NEW out-dir; resume requires identical reference/data/source/settings")
        else:
            if any(p.name != ".reference_replay.lock" for p in root.iterdir()):
                raise RuntimeError("Output directory already contains non-replay files")
            json_write(mp, plan)
        return launch(args, root, plan)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        worker(Path(sys.argv[2]))
    else:
        raise SystemExit(main())
