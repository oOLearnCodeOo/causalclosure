"""Launch independent ablations together, optionally using NVIDIA MPS (legacy v2).

No solver changes. Extra trainer arguments follow --. MPS on owns a private
controller and requires an exclusive whole-GPU allocation; existing never stops
an administrator's service. Each real training process verifies MPS membership.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from typing import Any, Iterator

HERE = Path(__file__).resolve().parent
VARIANTS = {"linear": ("dagma", "wg", "bounded_wg", "closure_raw", "smnc"),
            "nonlinear": ("dagma", "closure_raw", "smnc")}
DEFAULTS = {"linear": ("bounded_wg", "closure_raw"), "nonlinear": ("closure_raw",)}
OWNED_FLAGS = ("--data-dir", "--out-dir", "--variants", "--device", "--threads",
               "--resume", "--smoke", "--dry-run", "--include-official-dagma", "--help")
CAP = "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"
PIPE = "CUDA_MPS_PIPE_DIRECTORY"
LOG = "CUDA_MPS_LOG_DIRECTORY"
CVD = "CUDA_VISIBLE_DEVICES"


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextlib.contextmanager
def lock_file(path: Path) -> Iterator[None]:
    """Do not unlink flock files: unlinking introduces a second-writer race."""
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        if os.fstat(fd).st_uid != os.getuid():
            raise RuntimeError(f"Lock belongs to a different user: {path}")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another launcher is using {path}") from exc
        yield
    finally:
        os.close(fd)


def command(argv: list[str], env: dict[str, str], *, text: str | None = None,
            timeout: float = 10.) -> str:
    result = subprocess.run(argv, input=text, env=env, text=True, capture_output=True,
                            timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"{shlex.join(argv)} exited {result.returncode}: "
                           f"{result.stderr.strip()} {result.stdout.strip()}")
    return result.stdout.strip()


def control(executable: str, env: dict[str, str], text: str) -> str:
    result = command([executable], env, text=text + "\n", timeout=5.)
    if re.search(r"error|cannot|not found|invalid|unrecognized|unknown|unsupported|failed", result, re.I):
        raise RuntimeError(f"MPS command {text!r}: {result}")
    return result


def pid_list(text: str) -> list[int]:
    tokens = text.split()
    if any(not t.isdecimal() for t in tokens):
        raise RuntimeError(f"Unexpected legacy MPS response: {text!r}")
    return [int(t) for t in tokens]


def verify_membership(executable: str, env: dict[str, str], pid: int,
                      timeout: float = 20.) -> int:
    deadline = time.monotonic() + timeout
    detail = "No registered client"
    while time.monotonic() < deadline:
        try:
            for server in pid_list(control(executable, env, "get_server_list")):
                clients = pid_list(control(executable, env, f"get_client_list {server}"))
                if pid in clients:
                    return server
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            detail = str(exc)
        time.sleep(.2)
    raise RuntimeError(f"MPS requested but client PID {pid} was not verified: {detail}. "
                       "No silent fallback. Check service permissions/PID namespaces/legacy interface.")


def cuda_identity() -> dict[str, Any]:
    """CUDA-driver enumeration, inside a short subprocess with the inherited mask.

    Uses the logical CUDA device, never treats Slurm's ordinal as a physical
    nvidia-smi index. cuInit/enumeration does not retain a training context.
    """
    lib = ctypes.CDLL("libcuda.so.1")
    def call(name: str, *args: Any) -> None:
        status = getattr(lib, name)(*args)
        if status:
            raise RuntimeError(f"{name} returned CUDA error {status}")
    call("cuInit", 0)
    count = ctypes.c_int()
    call("cuDeviceGetCount", ctypes.byref(count))
    if count.value != 1:
        raise RuntimeError(f"Expected exactly one allocated visible GPU, got {count.value}; "
                           "keep the scheduler's CUDA_VISIBLE_DEVICES restriction")
    dev, major = ctypes.c_int(), ctypes.c_int()
    call("cuDeviceGet", ctypes.byref(dev), 0)
    raw = (ctypes.c_ubyte * 16)()
    name = "cuDeviceGetUuid_v2" if hasattr(lib, "cuDeviceGetUuid_v2") else "cuDeviceGetUuid"
    call(name, ctypes.byref(raw), dev)
    call("cuDeviceGetAttribute", ctypes.byref(major), 75, dev)  # compute capability major
    return {"uuid": "GPU-" + str(uuid.UUID(bytes=bytes(raw))), "compute_major": major.value}


def child_environment(base: dict[str, str], threads: int,
                      percentage: int | None) -> dict[str, str]:
    env = base.copy()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        env[name] = str(threads)
    env["PYTHONUNBUFFERED"] = "1"
    if percentage is not None:
        inherited = int(env.get(CAP, "100"))
        if not 1 <= inherited <= 100:
            raise ValueError(f"Invalid inherited {CAP}")
        env[CAP] = str(min(percentage, inherited))  # never raise the scheduler's cap
    return env


class MpsSession:
    """Lifecycle for one GPU. Only a controller created here may receive quit."""
    def __init__(self, args: argparse.Namespace, session: Path):
        self.args, self.session = args, session
        self.env = child_environment(dict(os.environ), args.threads, None)
        self.info: dict[str, Any] = {"mode": args.mps, "owned": False,
                                     "original_cuda_visible_devices": self.env.get(CVD)}
        self.temporary: Path | None = None
        self.owned = False
        self.executable: str | None = None
        self.locks = contextlib.ExitStack()

    def open(self) -> dict[str, str]:
        a = self.args
        inherited_pipe, inherited_cap = self.env.get(PIPE), self.env.get(CAP)
        if a.mps != "existing" and (inherited_pipe or inherited_cap):
            raise RuntimeError("Inherited MPS service/limits detected. Use --mps existing; "
                               "the launcher will not bypass scheduler MPS limits or replace its service.")
        if a.device == "cpu":
            return self.env
        if a.mps == "existing":
            path = a.mps_pipe_dir or inherited_pipe or "/tmp/nvidia-mps"
            self.env[PIPE] = str(Path(path).resolve())
        else:
            # A private empty pipe also prevents --mps off from attaching to a
            # default system MPS daemon. No service is started in off mode.
            self.temporary = Path(tempfile.mkdtemp(prefix=f"cc-mps-{os.getuid()}-", dir="/tmp"))
            self.env[PIPE] = str(self.temporary)
        if a.mps != "off":
            self.executable = shutil.which(a.mps_control)
            if not self.executable:
                raise RuntimeError("nvidia-cuda-mps-control not found; load the site's CUDA/MPS module "
                                   "or supply --mps-control. Nothing was launched.")
        if a.mps == "existing":
            # Preserve ALL site GPU remapping/limits; only read control state.
            pid_list(control(self.executable, self.env, "get_server_list"))
        else:
            if self.env.get("SLURM_JOB_ID") and not self.env.get(CVD):
                raise RuntimeError("Slurm job has no CUDA_VISIBLE_DEVICES mask; run within its allocated GPU step")
            identity = json.loads(command([sys.executable, str(Path(__file__).resolve()), "_cuda_identity"], self.env, timeout=a.startup_timeout))
            self.info["gpu"] = identity
            if a.mps == "on":
                if identity["compute_major"] < 7:
                    raise RuntimeError("Managed MPS requires a Volta-or-newer whole GPU")
                # UUIDs avoid MPS's ordinal remapping ambiguity. Only the GPU
                # observed through the original scheduler mask is selected.
                self.env[CVD] = identity["uuid"]
                gpu_lock = Path("/tmp") / f"cc-mps-{os.getuid()}-{identity['uuid']}.lock"
                self.locks.enter_context(lock_file(gpu_lock))
                smi = shutil.which("nvidia-smi")
                if not smi:
                    raise RuntimeError("nvidia-smi is required to check compute mode and other GPU users")
                mode = command([smi, "-i", identity["uuid"], "--query-gpu=compute_mode,mig.mode.current",
                                "--format=csv,noheader,nounits"], self.env)
                if "enabled" in mode.lower() or "prohibited" in mode.lower():
                    raise RuntimeError(f"Managed mode requires a usable whole GPU without MIG: {mode}")
                processes = command([smi, "-i", identity["uuid"], "--query-compute-apps=pid",
                                     "--format=csv,noheader,nounits"], self.env)
                if processes and "no running processes" not in processes.lower():
                    raise RuntimeError(f"Allocated GPU already has compute processes ({processes}). "
                                       "Do not start a second server; use an approved existing service.")
                self.info["compute_mode"] = mode
                logs = self.session / "mps_logs"
                logs.mkdir(mode=0o700)
                self.env[LOG] = str(logs)
                # Mark ownership before startup so a partially started daemon
                # can only be cleaned through this fresh, private pipe.
                self.owned = True
                self.info["owned"] = True
                with (logs / "startup.log").open("w") as log:
                    subprocess.run([self.executable, "-d"], env=self.env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=log, timeout=10., check=True)
                ready = False
                for _ in range(20):
                    try:
                        pid_list(control(self.executable, self.env, "get_server_list"))
                        ready = True
                        break
                    except (RuntimeError, subprocess.TimeoutExpired):
                        time.sleep(.2)
                if not ready:
                    raise RuntimeError(f"Private MPS controller did not become ready; inspect {logs}")
        self.env = child_environment(self.env, a.threads, a.active_thread_percentage)
        self.info.update(pipe_directory=self.env.get(PIPE),
                         client_cuda_visible_devices=self.env.get(CVD),
                         active_thread_percentage=self.env.get(CAP, "driver default"),
                         control=self.executable)
        return self.env

    def close(self) -> None:
        """Call only AFTER own worker processes exit. Never stops external MPS."""
        try:
            if self.owned:
                control(self.executable, self.env, "quit")
                self.owned = False
                self.info["stopped_owned_controller"] = True
            if self.temporary is not None:
                shutil.rmtree(self.temporary)
                self.temporary = None
        finally:
            # On quit failure leave the pipe for safe diagnosis; no blind PID kill.
            self.locks.close()


def worker(spec_path: Path) -> int:
    """Same PID does CUDA initialization, MPS verification, and actual training."""
    spec = json.loads(spec_path.read_text())
    def stop(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    torch = None
    try:
        ready: dict[str, Any] = {"pid": os.getpid(), "mps_verified": False}
        if spec["device"] == "cuda":
            import torch
            if torch.cuda.device_count() != 1:
                raise RuntimeError("Worker must see exactly one allocated GPU")
            torch.cuda.set_device(0)
            x = torch.ones(8, device="cuda", dtype=torch.float64)
            x.add_(1)
            torch.cuda.synchronize()
            del x
            ready["gpu_name"] = torch.cuda.get_device_name(0)
            if spec["mps"] != "off":
                ready["server_pid"] = verify_membership(spec["control"], dict(os.environ), os.getpid())
                ready["mps_verified"] = True
        save_json(Path(spec["ready"]), ready)
        deadline = time.monotonic() + spec["startup_timeout"]
        while not Path(spec["start"]).exists():
            if time.monotonic() > deadline:
                raise RuntimeError("Timed out waiting for the launcher start barrier")
            time.sleep(.05)
        sys.path.insert(0, str(Path(spec["runner"]).parent))
        sys.argv = [spec["runner"], *spec["arguments"]]
        runpy.run_path(spec["runner"], run_name="__main__")
        return 0
    finally:
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.synchronize()  # drain this client's outstanding GPU work before exit


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index("--") if "--" in argv else len(argv)
    own, extra = argv[:split], argv[split + 1:]
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--family", choices=VARIANTS, default="linear")
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--variants", nargs="+")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--threads", type=int, default=1, help="CPU threads PER process")
    p.add_argument("--mps", choices=("off", "on", "existing"), default="off")
    p.add_argument("--exclusive-gpu", action="store_true",
                   help="Confirm whole-GPU allocation AND permission to start user MPS; does not allocate hardware")
    p.add_argument("--mps-pipe-dir", help="Approved service pipe for --mps existing only")
    p.add_argument("--mps-control", default="nvidia-cuda-mps-control")
    p.add_argument("--active-thread-percentage", type=int, help="Optional per-client cap, NOT a reservation or memory partition")
    p.add_argument("--startup-timeout", type=float, default=120.)
    p.add_argument("--shutdown-timeout", type=float, default=30.)
    for flag in ("resume", "dry-run", "smoke", "fail-fast"):
        p.add_argument("--" + flag, action="store_true")
    a = p.parse_args(own)
    a.variants = a.variants or list(DEFAULTS[a.family])
    if len(set(a.variants)) != len(a.variants) or not set(a.variants) <= set(VARIANTS[a.family]):
        p.error(f"Unique variants required from {VARIANTS[a.family]}; official baselines use their original runner")
    if a.threads < 1 or not all(0 < v < float("inf") for v in (a.startup_timeout, a.shutdown_timeout)):
        p.error("Threads/timeouts must be positive and finite")
    if a.mps != "off" and a.device != "cuda":
        p.error("MPS requires --device cuda")
    if a.mps == "on" and not a.exclusive_gpu:
        p.error("--mps on requires --exclusive-gpu after confirming your allocation and site permission")
    if a.mps_pipe_dir and a.mps != "existing":
        p.error("--mps-pipe-dir is only for an existing administrator/user service")
    if a.active_thread_percentage is not None and (a.mps == "off" or not 1 <= a.active_thread_percentage <= 100):
        p.error("Active-thread percentage requires MPS and must be in 1..100")
    if a.smoke == (a.data_dir is not None):
        p.error("Supply --data-dir OR --smoke")
    for token in extra:
        key = token.split("=", 1)[0]
        # The old trainer argparse allows abbreviations: block them too.
        if key == "-h" or (key.startswith("--") and any(f.startswith(key) for f in OWNED_FLAGS)):
            p.error(f"{key} is controlled by the launcher and cannot follow --")
    a.extra = extra
    return a


def trainer_args(a: argparse.Namespace, variant: str) -> list[str]:
    args = ["--out-dir", str(a.out_dir.resolve() / variant), "--variants", variant,
            "--device", a.device, "--threads", str(a.threads)]
    args += ["--smoke"] if a.smoke else ["--data-dir", str(a.data_dir.resolve())]
    if a.resume:
        args += ["--resume"]
    return args + a.extra


def stop_workers(processes: list[subprocess.Popen], timeout: float) -> list[int]:
    for proc in processes:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
    end = time.monotonic() + timeout
    while time.monotonic() < end and any(p.poll() is None for p in processes):
        time.sleep(.1)
    forced = []
    for proc in processes:
        if proc.poll() is None:
            forced.append(proc.pid)
            proc.kill()
        proc.wait()
    return forced


def launch(a: argparse.Namespace) -> int:
    runner = HERE / f"run_smnc_{a.family}_ablation.py"
    tasks = {v: trainer_args(a, v) for v in a.variants}
    if not runner.is_file():
        raise FileNotFoundError(runner)
    if a.dry_run:
        print(json.dumps({"mps": a.mps, "tasks": {v: [sys.executable, str(runner), *args]
              for v, args in tasks.items()}, "note": "Plan only; no CUDA/MPS/file-content validation"}, indent=2))
        return 0
    if sys.platform != "linux":
        raise RuntimeError("This launcher targets Linux compute nodes")
    root = a.out_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with lock_file(root / ".parallel.lock"):
        signature = {"family": a.family, "variants": a.variants, "device": a.device,
                     "threads": a.threads, "mps": a.mps, "smoke": a.smoke, "extra": a.extra,
                     "data_dir": str(a.data_dir.resolve()) if a.data_dir else None,
                     "active_thread_percentage": a.active_thread_percentage,
                     "inherited_mps_cap": os.environ.get(CAP),
                     "source_hashes": {n: sha(HERE / n) for n in
                       ("run_parallel_ablation.py", f"run_smnc_{a.family}_ablation.py",
                        f"smnc_{a.family}_ablation.py", "smnc_linear_ablation.py", "run_smnc_linear_ablation.py")}}
        manifest = root / "parallel_manifest.json"
        if manifest.exists():
            if not a.resume or json.loads(manifest.read_text()) != signature:
                raise RuntimeError("Use a new out-dir; --resume requires identical parallel config/source/MPS mode")
        else:
            if any(p.name != ".parallel.lock" for p in root.iterdir()):
                raise RuntimeError("Refusing an existing nonempty directory without a parallel manifest")
            save_json(manifest, signature)
        session = root / "launches" / (time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8])
        session.mkdir(parents=True)
        mps = MpsSession(a, session)
        procs: list[subprocess.Popen] = []
        statuses: dict[str, Any] = {}
        logs = []
        cancelled = [0]
        def interrupt(signum: int, _frame: Any) -> None:
            cancelled[0] = signum
        old_handlers = {s: signal.signal(s, interrupt) for s in (signal.SIGTERM, signal.SIGINT)}
        start_time, training_start = time.monotonic(), None
        report: dict[str, Any] = {"status": "starting", "mps": mps.info, "tasks": statuses,
                                 "concurrent_runtime_not_isolated_benchmark": True}
        exit_code = 1
        try:
            save_json(root / "parallel_status.json", report)
            env = mps.open()
            if cancelled[0]:
                raise InterruptedError("Interrupted during MPS setup")
            barrier = session / "start"
            for variant, args in tasks.items():
                if cancelled[0]:
                    raise InterruptedError("Interrupted while starting workers")
                spec = {"device": a.device, "mps": a.mps, "control": mps.executable,
                        "runner": str(runner), "arguments": args,
                        "ready": str(session / (variant + ".ready.json")),
                        "start": str(barrier), "startup_timeout": a.startup_timeout}
                path = session / (variant + ".worker.json")
                save_json(path, spec)
                log_path = session / (variant + ".log")
                log = log_path.open("w")
                logs.append(log)
                proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "_worker", str(path)],
                                        env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                procs.append(proc)
                statuses[variant] = {"pid": proc.pid, "log": str(log_path), "returncode": None}
            deadline = time.monotonic() + a.startup_timeout
            while True:
                if cancelled[0]:
                    raise InterruptedError("Interrupted during startup")
                if any(p.poll() is not None for p in procs):
                    raise RuntimeError(f"Worker exited before all CUDA/MPS checks succeeded; inspect {session}")
                if all((session / (v + ".ready.json")).exists() for v in a.variants):
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError(f"Startup timeout; inspect {session}")
                time.sleep(.1)
            for v in a.variants:
                statuses[v]["preflight"] = json.loads((session / (v + ".ready.json")).read_text())
            barrier.touch()
            training_start = time.monotonic()
            report["status"] = "running"
            save_json(root / "parallel_status.json", report)
            print(f"Started {len(procs)} independent {a.family} tasks; MPS={a.mps}. Logs: {session}", flush=True)
            while any(p.poll() is None for p in procs):
                if cancelled[0]:
                    raise InterruptedError("Interrupted during training")
                if a.fail_fast and any(p.poll() not in (None, 0) for p in procs):
                    raise RuntimeError("A worker failed (--fail-fast)")
                time.sleep(.2)
            exit_code = int(any(p.returncode != 0 for p in procs))
            report["status"] = "success" if exit_code == 0 else "failed"
        except Exception as exc:
            report.update(status="cancelled" if cancelled[0] else "failed", error=str(exc), traceback=traceback.format_exc())
            exit_code = 128 + cancelled[0] if cancelled[0] else 1
            print(f"Launcher failed: {exc}", file=sys.stderr)
        finally:
            # Drain own clients FIRST, then quit only our private MPS controller.
            forced = stop_workers(procs, a.shutdown_timeout)
            workers_finished = time.monotonic()
            report["forced_worker_kills"] = forced
            if forced:
                report["warning"] = "Forced client termination may fault other MPS clients; inspect GPU/server logs"
            for v, proc in zip(a.variants, procs):
                statuses[v]["returncode"] = proc.returncode
            for log in logs:
                log.close()
            try:
                mps.close()
            except Exception as exc:
                report["cleanup_error"] = str(exc)
                report["status"], exit_code = "cleanup_failed", 1
            report["wall_seconds"] = time.monotonic() - start_time
            report["training_wall_seconds"] = None if training_start is None else workers_finished - training_start
            save_json(session / "status.json", report)
            save_json(root / "parallel_status.json", report)
            for s, handler in old_handlers.items():
                signal.signal(s, handler)
        return exit_code


if __name__ == "__main__":
    if sys.argv[1:2] == ["_cuda_identity"]:
        print(json.dumps(cuda_identity()))
    elif sys.argv[1:2] == ["_worker"]:
        raise SystemExit(worker(Path(sys.argv[2])))
    else:
        raise SystemExit(launch(parse()))
