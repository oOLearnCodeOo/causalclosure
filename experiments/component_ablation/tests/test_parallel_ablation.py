"""Launcher tests: CPU processes + mocked MPS lifecycle, NOT real GPU validation."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_parallel_ablation as p


def args(tmp_path, *extra):
    return p.parse(["--out-dir", str(tmp_path / "out"), "--smoke", "--device", "cpu", *extra])


@pytest.fixture(autouse=True)
def clear_site_mps(monkeypatch):
    for name in (p.PIPE, p.LOG, p.CAP, "SLURM_JOB_ID"):
        monkeypatch.delenv(name, raising=False)


def test_linear_defaults_and_separate_outputs(tmp_path):
    a = args(tmp_path)
    assert a.variants == ["bounded_wg", "closure_raw"]
    commands = [p.trainer_args(a, v) for v in a.variants]
    assert all("--include-official-dagma" not in c for c in commands)
    assert len({c[c.index("--out-dir") + 1] for c in commands}) == 2
    assert [c[c.index("--variants") + 1] for c in commands] == a.variants


def test_nonlinear_default_only_missing_raw(tmp_path):
    a = args(tmp_path, "--family", "nonlinear")
    assert a.variants == ["closure_raw"]


@pytest.mark.parametrize("flag", ["--out-dir", "--out", "--variants", "--var", "--device=cuda",
                                  "--threads", "--include-official-dagma", "--dry", "--help", "-h"])
def test_forwarded_launcher_overrides_are_rejected(tmp_path, flag):
    with pytest.raises(SystemExit):
        args(tmp_path, "--", flag)


def test_trainer_options_pass_through_unchanged(tmp_path):
    a = args(tmp_path, "--", "--mu-init", "10", "--lambda1", "0.03", "--lr", "3e-4")
    assert p.trainer_args(a, "bounded_wg")[-6:] == a.extra


@pytest.mark.parametrize("extra", [
    ["--mps", "on"], ["--mps", "existing"],
    ["--variants", "wg", "wg"], ["--variants", "dagma_official"],
    ["--threads", "0"], ["--startup-timeout", "nan"],
    ["--active-thread-percentage", "50"], ["--mps-pipe-dir", "/tmp/site"],
])
def test_invalid_launch_settings(tmp_path, extra):
    with pytest.raises(SystemExit):
        args(tmp_path, *extra)


def test_on_requires_exclusive_confirmation(tmp_path):
    with pytest.raises(SystemExit):
        p.parse(["--out-dir", str(tmp_path), "--smoke", "--mps", "on"])


def test_dry_run_no_cuda_and_no_output_creation(tmp_path, capsys):
    a = p.parse(["--out-dir", str(tmp_path / 'new'), "--smoke", "--mps", "on",
                 "--exclusive-gpu", "--dry-run"])
    assert p.launch(a) == 0
    assert not a.out_dir.exists()
    assert json.loads(capsys.readouterr().out)["mps"] == "on"


def test_client_caps_do_not_raise_site_limit():
    original = {p.CAP: "25", p.CVD: "0", p.PIPE: "/tmp/site"}
    env = p.child_environment(original, 1, 50)
    assert env[p.CAP] == "25" and env[p.CVD] == "0" and env[p.PIPE] == "/tmp/site"
    assert original == {p.CAP: "25", p.CVD: "0", p.PIPE: "/tmp/site"}
    assert p.child_environment({}, 2, None).get(p.CAP) is None
    assert p.child_environment({p.CAP: "75"}, 2, 30)[p.CAP] == "30"


def test_membership_requires_actual_pid(monkeypatch):
    calls = []
    def ctl(exe, env, cmd):
        calls.append(cmd)
        return "41 42" if cmd == "get_server_list" else ("17 18" if cmd.endswith("41") else "19 23")
    monkeypatch.setattr(p, "control", ctl)
    assert p.verify_membership("control", {}, 23, .5) == 42
    assert calls == ["get_server_list", "get_client_list 41", "get_client_list 42"]
    with pytest.raises(RuntimeError, match="not verified"):
        p.verify_membership("control", {}, 99, .01)


def test_mps_command_error_is_not_success(monkeypatch):
    monkeypatch.setattr(p, "command", lambda *a, **kw: "Unknown command")
    with pytest.raises(RuntimeError):
        p.control("control", {}, "get_server_list")
    with pytest.raises(RuntimeError):
        p.pid_list("Error 42")


@pytest.mark.parametrize("name,value", [(p.PIPE, "/tmp/site-mps"), (p.CAP, "25")])
def test_never_bypass_inherited_mps_in_off_or_owned_mode(tmp_path, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    a = args(tmp_path)
    session = p.MpsSession(a, tmp_path)
    with pytest.raises(RuntimeError, match="Inherited"):
        session.open()
    session.close()


def test_existing_preserves_mask_and_never_sends_quit(tmp_path, monkeypatch):
    monkeypatch.setenv(p.PIPE, str(tmp_path / "site"))
    monkeypatch.setenv(p.CVD, "0")
    monkeypatch.setenv(p.CAP, "25")
    a = p.parse(["--out-dir", str(tmp_path/'out'), "--smoke", "--mps", "existing",
                 "--active-thread-percentage", "50"])
    monkeypatch.setattr(p.shutil, "which", lambda cmd: "/usr/bin/" + cmd)
    calls = []
    monkeypatch.setattr(p, "control", lambda exe, env, cmd: calls.append((env.copy(), cmd)) or "42")
    session = p.MpsSession(a, tmp_path)
    env = session.open()
    session.close()
    assert calls[0][1] == "get_server_list" and len(calls) == 1
    assert env[p.CVD] == "0" and env[p.CAP] == "25"
    assert session.temporary is None and session.owned is False


def mock_owned(tmp_path, monkeypatch, *, processes="", mode="Default, Disabled"):
    monkeypatch.setenv(p.CVD, "3")
    monkeypatch.setattr(p.shutil, "which", lambda cmd: "/usr/bin/" + cmd)
    def command(argv, env, **kwargs):
        if argv[-1] == "_cuda_identity":
            assert env[p.CVD] == "3"  # inherited ordinal, not guessed physical mapping
            return json.dumps({"uuid": "GPU-" + "a" * 32, "compute_major": 8})
        if "--query-compute-apps=pid" in argv:
            return processes
        return mode
    monkeypatch.setattr(p, "command", command)
    calls = []
    monkeypatch.setattr(p, "control", lambda exe, env, cmd: calls.append((env.copy(), cmd)) or "")
    monkeypatch.setattr(p.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 0))
    a = p.parse(["--out-dir", str(tmp_path/'out'), "--smoke", "--mps", "on", "--exclusive-gpu"])
    return a, calls


def test_owned_uses_uuid_private_pipe_and_scoped_cleanup(tmp_path, monkeypatch):
    a, calls = mock_owned(tmp_path, monkeypatch)
    session = p.MpsSession(a, tmp_path)
    env = session.open()
    pipe = Path(env[p.PIPE])
    assert env[p.CVD] == "GPU-" + "a" * 32
    assert pipe != Path('/tmp/nvidia-mps') and pipe.stat().st_mode & 0o777 == 0o700
    session.close()
    assert not pipe.exists()
    assert calls[-1][1] == "quit"
    assert all(c[0][p.PIPE] == str(pipe) for c in calls)
    assert os.environ[p.CVD] == "3"  # parent environment untouched


@pytest.mark.parametrize("kwargs", [{"processes":"12345"}, {"mode":"Default, Enabled"},
                                    {"mode":"Prohibited, Disabled"}])
def test_managed_rejects_busy_mig_or_prohibited_gpu(tmp_path, monkeypatch, kwargs):
    a, calls = mock_owned(tmp_path, monkeypatch, **kwargs)
    session = p.MpsSession(a, tmp_path)
    with pytest.raises(RuntimeError):
        session.open()
    session.close()
    assert calls == []


def test_gpu_lock_prevents_second_owned_controller(tmp_path):
    with p.lock_file(tmp_path/'lock'):
        with pytest.raises(RuntimeError, match="Another launcher"):
            with p.lock_file(tmp_path/'lock'):
                pass
    with p.lock_file(tmp_path/'lock'):
        pass


FAKE_RUNNER = r'''
import argparse,json,time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--out-dir',type=Path); p.add_argument('--variants')
p.add_argument('--threads'); p.add_argument('--device'); p.add_argument('--smoke',action='store_true')
p.add_argument('--resume',action='store_true'); p.add_argument('--delay',type=float,default=.4)
p.add_argument('--fail-variant',default='')
a=p.parse_args(); a.out_dir.mkdir(parents=True,exist_ok=True)
start=time.monotonic(); time.sleep(a.delay)
(a.out_dir/'times.json').write_text(json.dumps({'start':start,'end':time.monotonic()}))
raise SystemExit(7 if a.variants==a.fail_variant else 0)
'''


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    root = tmp_path/'code'
    root.mkdir()
    shutil.copy2(p.__file__, root/'run_parallel_ablation.py')
    for family in ('linear', 'nonlinear'):
        (root/f'run_smnc_{family}_ablation.py').write_text(FAKE_RUNNER)
        (root/f'smnc_{family}_ablation.py').write_text('# fake solver for launcher tests only\n')
    monkeypatch.setattr(p, 'HERE', root)
    return root


def test_two_cpu_workers_overlap_and_return_codes(tmp_path, fake_repo):
    a = args(tmp_path)
    assert p.launch(a) == 0
    rows = [json.loads((a.out_dir/v/'times.json').read_text()) for v in a.variants]
    assert max(r['start'] for r in rows) < min(r['end'] for r in rows)
    status = json.loads((a.out_dir/'parallel_status.json').read_text())
    assert status['status'] == 'success'
    assert len({v['pid'] for v in status['tasks'].values()}) == 2
    assert all(r['returncode'] == 0 for r in status['tasks'].values())
    with pytest.raises(RuntimeError, match="identical"):
        p.launch(a)
    a.resume = True
    assert p.launch(a) == 0
    a.threads = 2
    with pytest.raises(RuntimeError, match="identical"):
        p.launch(a)


def test_failed_child_is_not_reported_success(tmp_path, fake_repo):
    a = args(tmp_path, '--', '--fail-variant', 'closure_raw')
    assert p.launch(a) == 1
    status = json.loads((a.out_dir/'parallel_status.json').read_text())
    assert status['tasks']['closure_raw']['returncode'] == 7
    assert status['tasks']['bounded_wg']['returncode'] == 0


def test_missing_runner_option_fails_and_logs(tmp_path, fake_repo):
    a = args(tmp_path, '--', '--unknown-training-option')
    assert p.launch(a) == 1
    assert json.loads((a.out_dir/'parallel_status.json').read_text())['status'] == 'failed'


def test_sigterm_stops_owned_workers(tmp_path, fake_repo):
    root = tmp_path/'cancel'
    proc = subprocess.Popen([sys.executable,str(fake_repo/'run_parallel_ablation.py'),
        '--out-dir',str(root),'--smoke','--device','cpu','--shutdown-timeout','2',
        '--','--delay','60'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline=time.monotonic()+10
        status = None
        while time.monotonic()<deadline:
            if (root/'parallel_status.json').exists():
                status=json.loads((root/'parallel_status.json').read_text())
                if status['status']=='running': break
            time.sleep(.1)
        assert status['status']=='running'
        proc.terminate()
        assert proc.wait(timeout=10)==143
        final=json.loads((root/'parallel_status.json').read_text())
        assert final['status']=='cancelled'
        assert all(r['returncode'] is not None for r in final['tasks'].values())
        assert final['forced_worker_kills']==[]
    finally:
        if proc.poll() is None: proc.kill(); proc.wait()
