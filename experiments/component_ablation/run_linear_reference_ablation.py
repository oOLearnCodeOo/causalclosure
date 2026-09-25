"""Replay per-dataset SMNC configs; change only mu_cycle or smnc_gamma.

Reference root may be the experiment root or its unique policy subdirectory.
No shared hyperparameter overrides are accepted. Nonlinear is not modified.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import importlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VARIANTS = ("bounded_wg", "closure_raw", "smnc")
CHANGES = {"bounded_wg": {"mu_cycle": 0.0}, "closure_raw": {"smnc_gamma": 0.0}, "smnc": {}}
GROUP = re.compile(r"d(?P<d>\d+)_s0(?P<s0>\d+)_er(?P<er>\d+)_result")


def core_module():
    src = ROOT / "src"
    if not (src / "differentiable_order_wg_newv2_debug.py").is_file():
        raise FileNotFoundError("Run this file within the CausalClosure repository")
    sys.path.insert(0, str(src))
    mod = importlib.import_module("differentiable_order_wg_newv2_debug")
    if Path(mod.__file__).resolve() != (src / "differentiable_order_wg_newv2_debug.py").resolve():
        raise RuntimeError("A different solver module shadowed CausalClosure/src")
    return mod


def canonical(x):
    return json.loads(json.dumps(x, sort_keys=True, allow_nan=False))


def derive_config(reference, variant):
    from dataclasses import asdict, fields
    mod = core_module()
    expected = {f.name for f in fields(mod.DagmaWGNewV2Config)}
    if set(reference) != expected:
        raise ValueError(f"Reference cfg_used schema differs: missing={sorted(expected-set(reference))}; extra={sorted(set(reference)-expected)}")
    if variant not in VARIANTS:
        raise ValueError(variant)
    if (float(reference["mu_rel"]) != 0 or reference["hard_forbid_direct_from_order"] is not False
            or reference["barrier_on"] != "A"):
        raise ValueError("Reference must be cue-free, no hard order mask, barrier_on=A")
    if (float(reference["smnc_gamma"]) != 1 or float(reference["mu_cycle"]) <= 0
            or reference["cycle_head"] not in ("smnc_all", "smnc_final")):
        raise ValueError("Reference must actually use normalized closure (gamma=1, positive mu_cycle)")
    requested = {**reference, **CHANGES[variant]}
    cfg = mod.DagmaWGNewV2Config(**requested)
    used = canonical(asdict(cfg))
    changed = sorted(k for k in reference if canonical(reference[k]) != used[k])
    if set(changed) != set(CHANGES[variant]):
        raise RuntimeError(f"Unexpected config changes: {changed}")
    return cfg, used, changed


def discover(reference_root, args):
    from run_smnc_linear_ablation import digest_file
    tasks, seen = [], set()
    for path in sorted(reference_root.rglob("metrics.json")):
        match, mid = GROUP.fullmatch(path.parent.parent.name), re.fullmatch(r"m=(\d+)", path.parent.name)
        if match is None or mid is None:
            continue
        d, s0, er, m = int(match['d']), int(match['s0']), int(match['er']), int(mid[1])
        if any(values is not None and value not in values for values, value in
               ((args.dims, d), (args.ers, er), (args.seeds, m))):
            continue
        key = d, s0, er, m
        if key in seen:
            raise ValueError(f"Multiple reference runs for {key}; point --reference-root at ONE policy folder")
        payload = json.loads(path.read_text())
        if tuple(int(payload[k]) for k in ("d", "s0", "er", "m")) != key:
            raise ValueError(f"Reference path/JSON identity mismatch: {path}")
        if payload.get("status", "success") not in ("success", "completed"):
            raise ValueError(f"Reference is not successful: {path}")
        for name in ("order_mode", "dataset_order_mode"):
            if name in payload and payload[name] != "none":
                raise ValueError(f"Reference has {name}={payload[name]}")
        if payload.get("used_order", False) is not False:
            raise ValueError(f"Reference used order information: {path}")
        cfg = payload.get("cfg_used")
        if not isinstance(cfg, dict) or "seed" not in payload:
            raise ValueError(f"Reference missing cfg_used/seed: {path}")
        derive_config(cfg, "smnc")  # reject missing fields; NEVER fill from new defaults
        data = Path(payload["dataset_path"]).expanduser()
        if not data.is_absolute() or not data.is_file():
            raise FileNotFoundError(f"Reference dataset_path is not an existing absolute file: {data}")
        tasks.append(dict(d=d, s0=s0, er=er, m=m, seed=int(payload["seed"]), path=str(data.resolve()),
                          cfg_reference=cfg, reference_path=str(path.resolve()),
                          reference_sha256=digest_file(path), dataset_seed=payload.get("dataset_seed"),
                          reference_raw=payload.get("raw"), reference_topk=payload.get("topk")))
        seen.add(key)
    tasks.sort(key=lambda r: (r["d"], r["s0"], r["er"], r["m"]))
    if args.limit is not None:
        tasks = tasks[:args.limit]
    if not tasks:
        raise ValueError("No reference d*_s0*_er*_result/m=*/metrics.json matched")
    return tasks


def fit_one(x, cfg):
    """Wrap auditing only; successful optimizer calls are unchanged."""
    mod = core_module()
    class Audited(mod.DagmaTorchLinearWGNewV2):
        def minimize(self, *a, **kw):
            out = super().minimize(*a, **kw)
            self.attempts.append(dict(success=bool(out[2]), mu=float(kw["mu"]),
                                      s=float(kw["s"]), lr_start=float(kw["lr"]), lr_end=float(out[3])))
            return out
    model = Audited(x.shape[1], work_device=x.device, dtype=x.dtype, verbose=cfg.verbose)
    model.attempts = []
    thresholded = model.fit(x, cfg)  # intentionally same solver, init, clipping, retries, early stopping
    if sum(a["success"] for a in model.attempts) != int(cfg.T):
        raise RuntimeError("Reference solver did not complete all outer stages; not a successful fit")
    return model, thresholded


def run_variant(plan, variant, out_root):
    import numpy as np
    import torch
    from run_smnc_linear_ablation import digest_file, evaluate, fingerprint, json_write, load_dataset
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(plan["threads"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    experiment = fingerprint(plan)
    for task in plan["datasets"]:
        cfg, used, changed = derive_config(task["cfg_reference"], variant)
        folder = out_root / variant / f"d{task['d']}_s0{task['s0']}_er{task['er']}_result" / f"m={task['m']}"
        folder.mkdir(parents=True, exist_ok=True)
        mp, rp = folder / "metrics.json", folder / "result.pt"
        if mp.exists():
            old = json.loads(mp.read_text())
            if old.get("experiment_id") != experiment:
                raise RuntimeError(f"Incompatible existing result: {mp}")
            if old.get("status") == "success":
                if not rp.is_file() or digest_file(rp) != old.get("result_sha256"):
                    raise RuntimeError(f"Missing/corrupt result: {rp}")
                print(f"SKIP {variant} {task['d']}/{task['s0']}/{task['m']}", flush=True)
                continue
        record = {k: task[k] for k in ("d", "s0", "er", "m", "seed")}
        record.update(variant=variant, status="failed", experiment_id=experiment,
                      cfg_used=used, cfg_reference=task["cfg_reference"], changed_cfg_fields=changed,
                      reference_path=task["reference_path"], reference_sha256=task["reference_sha256"],
                      dataset_sha256=task["sha256"], reference_raw=task["reference_raw"])
        try:
            if digest_file(Path(task["path"])) != task["sha256"]:
                raise RuntimeError("Dataset changed since reference plan was frozen")
            x, truth = load_dataset(task, plan["trust_pickle"])
            if task["dataset_seed"] is not None:
                obj = torch.load(task["path"], map_location="cpu", weights_only=not plan["trust_pickle"])
                if int(obj.get("seed", task["seed"])) != int(task["dataset_seed"]):
                    raise ValueError("Dataset seed no longer matches reference")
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
            a = model.A_raw_est.detach()
            if not bool(torch.isfinite(a).all()):
                raise FloatingPointError("Nonfinite final adjacency")
            raw, topk, ar, at = evaluate(a, truth, float(cfg.w_threshold), int(task["s0"]))
            # Historical TOPK often used thresholded A: retain BOTH diagnostics with explicit names.
            _, topk_thr, _, att = evaluate(thresholded, truth, 0., int(task["s0"]))
            payload = dict(A_continuous=a.cpu(), A_thresholded=thresholded.detach().cpu(),
                           A_topk=torch.tensor(at), A_topk_after_threshold=torch.tensor(att),
                           cfg_used=used, cfg_reference=task["cfg_reference"], changed_cfg_fields=changed,
                           experiment_id=experiment, attempts=model.attempts)
            temp = rp.with_suffix(".tmp")
            torch.save(payload, temp)
            temp.replace(rp)
            record.update(status="success", raw=raw, topk=topk, topk_after_threshold=topk_thr,
                          runtime_seconds=elapsed, attempts=model.attempts, result_sha256=digest_file(rp))
            json_write(mp, record)
            print(f"DONE {variant} d={task['d']} s0={task['s0']} m={task['m']} lambda1={cfg.lambda1} changes={changed} dSHD={raw['shd_directed_edgewise']}", flush=True)
        except Exception as exc:
            record.update(error=repr(exc), traceback=traceback.format_exc())
            json_write(mp, record)
            raise


def worker(spec_path):
    spec = json.loads(spec_path.read_text())
    plan = json.loads(Path(spec["plan"]).read_text())
    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    import torch
    from run_smnc_linear_ablation import json_write
    ready = dict(pid=os.getpid(), mps_verified=False)
    try:
        if plan["device"] == "cuda":
            if torch.cuda.device_count() != 1:
                raise RuntimeError("Exactly one visible allocated GPU is required")
            torch.ones(1, device="cuda").add_(1)
            torch.cuda.synchronize()
            if plan["mps"] != "off":
                from run_parallel_ablation import verify_membership
                ready["server_pid"] = verify_membership(spec["control"], dict(os.environ), os.getpid())
                ready["mps_verified"] = True
        json_write(Path(spec["ready"]), ready)
        deadline = time.monotonic() + spec["startup_timeout"]
        while not Path(spec["start"]).exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("Replay worker startup barrier timed out")
            time.sleep(.1)
        run_variant(plan, spec["variant"], Path(spec["out_root"]))
    finally:
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--reference-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=["bounded_wg", "closure_raw"])
    for name in ("dims", "ers", "seeds"):
        p.add_argument("--"+name, type=int, nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--mps", choices=("off", "on", "existing"), default="off")
    p.add_argument("--mps-pipe-dir")
    p.add_argument("--mps-control", default="nvidia-cuda-mps-control")
    p.add_argument("--active-thread-percentage", type=int)
    p.add_argument("--startup-timeout", type=float, default=120.)
    for name in ("dry-run", "resume", "trust-pickle", "exclusive-gpu"):
        p.add_argument("--"+name, action="store_true")
    a = p.parse_args(argv)
    if (a.threads < 1 or len(set(a.variants)) != len(a.variants)
            or (a.limit is not None and a.limit < 1) or not math.isfinite(a.startup_timeout) or a.startup_timeout <= 0):
        p.error("Invalid threads/limit/timeout/duplicate variants")
    if a.mps != "off" and a.device != "cuda":
        p.error("MPS requires CUDA")
    if a.mps == "on" and not a.exclusive_gpu:
        p.error("--mps on requires an approved whole-GPU allocation and --exclusive-gpu")
    if a.mps_pipe_dir and a.mps != "existing":
        p.error("--mps-pipe-dir requires --mps existing")
    if a.active_thread_percentage is not None and (a.mps == "off" or not 1 <= a.active_thread_percentage <= 100):
        p.error("Active thread cap requires MPS and a value in 1..100")
    if not a.reference_root.is_dir():
        p.error("Reference root does not exist")
    return a


def main(argv=None):
    args = parse(argv)
    from run_smnc_linear_ablation import digest_file, json_write, summarize
    tasks = discover(args.reference_root.resolve(), args)
    print(f"{len(tasks)} reference datasets x {len(args.variants)} variants = {len(tasks)*len(args.variants)} fits")
    for task in tasks:
        print(json.dumps(dict(d=task['d'], s0=task['s0'], er=task['er'], m=task['m'],
              lambda1=task['cfg_reference']['lambda1'], z_init_offdiag=task['cfg_reference']['z_init_offdiag'],
              mu_init=task['cfg_reference']['mu_init'], mu_cycle=task['cfg_reference']['mu_cycle'],
              changes={v: derive_config(task['cfg_reference'], v)[2] for v in args.variants})))
    if args.dry_run:
        return 0
    sources = [Path(__file__).resolve(), Path(core_module().__file__), HERE/'run_smnc_linear_ablation.py', HERE/'smnc_linear_ablation.py']
    if args.device == "cuda":
        sources.append(HERE/'run_parallel_ablation.py')
    import numpy as np
    import torch
    plan = canonical(dict(kind="linear_per_reference_cfg_v1", reference_root=str(args.reference_root.resolve()),
        variants=args.variants, device=args.device, threads=args.threads, mps=args.mps,
        active_thread_percentage=args.active_thread_percentage, inherited_cap=os.environ.get('CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'),
        trust_pickle=args.trust_pickle, environment=dict(torch=str(torch.__version__), numpy=np.__version__, python=sys.version),
        sources={str(s.relative_to(ROOT)): digest_file(s) for s in sources},
        datasets=[{**t, 'sha256': digest_file(Path(t['path']))} for t in tasks]))
    root = args.out_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.reference_replay.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another replay launcher owns this output directory") from exc
        mp = root/'manifest.json'
        if mp.exists():
            if not args.resume or json.loads(mp.read_text()) != plan:
                raise RuntimeError("Use a NEW out-dir; resume requires identical reference configs/data/source/settings")
        else:
            if any(x.name != '.reference_replay.lock' for x in root.iterdir()):
                raise RuntimeError("Output directory already contains non-replay files")
            json_write(mp, plan)
        session = root/'launches'/uuid.uuid4().hex[:12]
        session.mkdir(parents=True)
        manager, processes, logs = None, [], []
        status = dict(state="starting", mps=args.mps, tasks={}, concurrent_runtime=True)
        cancelled = [0]
        def interrupt(signum, _frame):
            cancelled[0] = signum
        previous = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
        started = time.monotonic()
        code = 1
        try:
            env = dict(os.environ)
            for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
                env[key] = str(args.threads)
            if args.device == 'cuda':
                from run_parallel_ablation import MpsSession
                manager = MpsSession(args, session)
                env = manager.open()
                status['mps_session'] = manager.info
            for v in args.variants:
                if cancelled[0]:
                    raise InterruptedError('Cancelled during startup')
                spec = dict(plan=str(mp), variant=v, out_root=str(root), ready=str(session/f'{v}.ready.json'),
                            start=str(session/'start'), startup_timeout=args.startup_timeout,
                            control=manager.executable if manager else None)
                sp = session/f'{v}.spec.json'
                json_write(sp,spec)
                log = (session/f'{v}.log').open('w'); logs.append(log)
                proc = subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'_worker',str(sp)],
                                        env=env,stdout=log,stderr=subprocess.STDOUT)
                processes.append(proc); status['tasks'][v]=dict(pid=proc.pid,log=str(session/f'{v}.log'))
            deadline = time.monotonic()+args.startup_timeout
            while not all((session/f'{v}.ready.json').exists() for v in args.variants):
                if cancelled[0] or any(p.poll() is not None for p in processes) or time.monotonic()>deadline:
                    raise RuntimeError(f'Startup failed; inspect {session}')
                time.sleep(.1)
            for v in args.variants:
                status['tasks'][v]['preflight']=json.loads((session/f'{v}.ready.json').read_text())
            (session/'start').touch(); status['state']='running'
            json_write(root/'parallel_status.json',status)
            print(f"Launched {args.variants}. Logs: {session}",flush=True)
            while any(p.poll() is None for p in processes):
                if cancelled[0]:
                    raise InterruptedError('Cancelled during training')
                time.sleep(.2)
            code=int(any(p.returncode != 0 for p in processes)); status['state']='success' if code==0 else 'failed'
        except Exception as exc:
            status.update(state='failed',error=repr(exc)); print(str(exc),file=sys.stderr)
            code=128+cancelled[0] if cancelled[0] else 1
        finally:
            for p in processes:
                if p.poll() is None: p.terminate()
            deadline=time.monotonic()+30
            while any(p.poll() is None for p in processes) and time.monotonic()<deadline: time.sleep(.1)
            status['forced_kills']=[]
            for v,p in zip(args.variants,processes):
                if p.poll() is None: p.kill(); status['forced_kills'].append(p.pid)
                p.wait(); status['tasks'][v]['returncode']=p.returncode
            for log in logs: log.close()
            if manager:
                try: manager.close()
                except Exception as exc: status['cleanup_error']=str(exc); code=1
            status['wall_seconds']=time.monotonic()-started
            json_write(session/'status.json',status); json_write(root/'parallel_status.json',status)
            for s,h in previous.items(): signal.signal(s,h)
            records=[json.loads(p.read_text()) for v in args.variants for p in (root/v).glob('d*_result/m=*/metrics.json')]
            summarize(root,records)
        return code


if __name__ == '__main__':
    if sys.argv[1:2] == ['_worker']:
        worker(Path(sys.argv[2]))
    else:
        raise SystemExit(main())
