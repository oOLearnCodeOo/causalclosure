"""Run: python -m pytest -q tests/test_smnc_linear_ablation.py.

Optional historical implementation parity:
SMNC_REFERENCE_MODULE=/path/to/differentiable_order_wg_newv2_debug.py python -m pytest -q
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smnc_linear_ablation import (
    NEG_INF, VARIANTS, AblationConfig, LinearAblationSolver,
    closure_scores, cycle_loss, soft_maxplus, variant_config,
)
from run_smnc_linear_ablation import discover, evaluate, is_dag, main, metrics


torch.set_num_threads(1)


def test_gamma_only_difference():
    base = AblationConfig()
    raw, norm = (asdict(variant_config(base, v)) for v in ("closure_raw", "smnc"))
    assert [k for k in raw if raw[k] != norm[k]] == ["smnc_gamma"]
    assert raw["smnc_gamma"] == 0 and norm["smnc_gamma"] == 1
    for variant in VARIANTS[:3]:
        assert variant_config(base, variant).mu_cycle == 0


@pytest.mark.parametrize("backend", ["stable_gemm", "exact"])
def test_normalization_and_finite_gradients(backend):
    torch.manual_seed(7)
    log_g = F.logsigmoid(torch.randn(5, 5, dtype=torch.float64)).requires_grad_()
    base = AblationConfig(smnc_matmul_backend=backend, head_dtype="float64")
    raw, norm = closure_scores(log_g, base)
    raw0, norm0 = closure_scores(log_g, replace(base, smnc_gamma=0))
    torch.testing.assert_close(raw, raw0, rtol=0, atol=0)
    torch.testing.assert_close(raw, norm0, rtol=0, atol=0)
    for k in range(raw.shape[0]):
        torch.testing.assert_close(norm[k], raw[k] / 2**k)
    g, = torch.autograd.grad(F.softplus(norm[-1].diagonal()).mean(), (log_g,))
    assert torch.isfinite(g).all()
    assert g.abs().sum() > 0


def test_exact_and_gemm_agree():
    torch.manual_seed(21)
    x = (-torch.rand(5, 5, dtype=torch.float64)).requires_grad_()
    y = (-torch.rand(5, 5, dtype=torch.float64)).requires_grad_()
    a, b = (soft_maxplus(x, y, 0.1, backend) for backend in ("stable_gemm", "exact"))
    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    ga = torch.autograd.grad(a.sum(), (x, y), retain_graph=True)
    gb = torch.autograd.grad(b.sum(), (x, y))
    for left, right in zip(ga, gb):
        torch.testing.assert_close(left, right, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("backend", ["stable_gemm", "exact"])
def test_absent_paths_do_not_create_cycles_or_nan_gradients(backend):
    x = torch.full((5, 5), NEG_INF, dtype=torch.float64)
    x[0, 1], x[1, 2], x[2, 3], x[3, 4] = -0.5, -0.7, -0.6, -0.8
    x.requires_grad_()
    raw, norm = closure_scores(x, AblationConfig(smnc_matmul_backend=backend))
    assert (raw[-1].diagonal() < NEG_INF / 2).all()
    loss = F.softplus(norm[-1].diagonal()).mean()
    g, = torch.autograd.grad(loss, (x,))
    assert loss.item() == 0
    assert torch.isfinite(g).all()
    assert torch.count_nonzero(g) == 0


def test_metrics_count_reversal_twice_and_no_projection():
    truth = np.array([[0, 1], [0, 0]], bool)
    reversed_edge = truth.T
    assert metrics(truth, reversed_edge)["shd_directed_edgewise"] == 2
    assert is_dag(truth)
    assert not is_dag(truth | truth.T)


def test_topk_uses_unthresholded_adjacency():
    a = torch.tensor([[0., 0.09, -0.07], [0., 0., 0.01], [0., 0., 0.]], dtype=torch.float64)
    truth = np.array([[0, 1, 1], [0, 0, 0], [0, 0, 0]], bool)
    raw, top, _, at = evaluate(a, truth, threshold=0.1, k=2)
    assert raw["pred_size_dir"] == 0
    assert top["pred_size_dir"] == 2 and top["f1_dir"] == 1
    assert np.count_nonzero(at) == 2


@pytest.mark.parametrize("variant", VARIANTS)
def test_all_variants_start_at_zero_and_obey_budget(variant):
    torch.manual_seed(2)
    x = torch.randn(64, 5, dtype=torch.float64)
    cfg = variant_config(AblationConfig(T=2, s=(1., 0.9), warm_iter=5, max_iter=7,
                                       checkpoint=5, lr=1e-3), variant)
    solver = LinearAblationSolver(cfg)
    a = solver.fit(x)
    assert torch.count_nonzero(solver.A_init) == 0
    assert torch.count_nonzero(a.diagonal()) == 0
    assert torch.isfinite(a).all()
    assert solver.total_updates == 12
    assert solver.closure_grad_evals == (12 if variant in ("closure_raw", "smnc") else 0)
    assert sum(r["success"] for r in solver.attempts) == 2


def test_direct_a_against_independent_numpy_updates():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 4))
    cfg = variant_config(AblationConfig(T=1, s=(1.,), max_iter=15, checkpoint=15,
                                       lr=1e-3), "dagma")
    result = LinearAblationSolver(cfg).fit(torch.tensor(x)).numpy()
    xc, eye = x - x.mean(0), np.eye(4)
    cov = xc.T @ xc / len(x)
    a, m, v = np.zeros((4, 4)), np.zeros((4, 4)), np.zeros((4, 4))
    for t in range(1, 16):
        inv = np.linalg.inv(eye - a * a) + 1e-16
        grad = (-cfg.mu_init * cov @ (eye - a) + cfg.mu_init * cfg.lambda1 * np.sign(a) + 2 * a * inv.T) * (1 - eye)
        m = cfg.beta_1 * m + (1 - cfg.beta_1) * grad
        v = cfg.beta_2 * v + (1 - cfg.beta_2) * grad**2
        a -= cfg.lr * (m / (1 - cfg.beta_1**t)) / (np.sqrt(v / (1 - cfg.beta_2**t)) + cfg.adam_eps)
    np.testing.assert_allclose(result, a, rtol=1e-11, atol=1e-13)


def test_failed_stage_raises(monkeypatch):
    cfg = variant_config(AblationConfig(max_retry=2, T=1, s=(1.,), max_iter=2), "dagma")
    solver = LinearAblationSolver(cfg)
    monkeypatch.setattr(solver, "domain", lambda a, s: (False, torch.zeros_like(a)))
    with pytest.raises(RuntimeError, match="Stage 1 failed"):
        solver.fit(torch.randn(20, 3, dtype=torch.float64))
    assert len(solver.attempts) == 2


def test_zero_data_is_finite():
    c = variant_config(AblationConfig(T=1, s=(1.,), max_iter=3, checkpoint=1, tol=1e-6), "dagma")
    a = LinearAblationSolver(c).fit(torch.zeros(10, 3, dtype=torch.float64))
    assert torch.count_nonzero(a) == 0


def test_smoke_resume_and_reject_config_drift(tmp_path):
    args = ["--smoke", "--device", "cpu", "--out-dir", str(tmp_path)]
    assert main(args) == 0
    files = list(tmp_path.glob("d*/m=*/*/metrics.json"))
    assert len(files) == 5
    assert all(json.loads(p.read_text())["status"] == "success" for p in files)
    assert main(args + ["--resume"]) == 0
    with pytest.raises(RuntimeError, match="identical manifest"):
        main(args + ["--resume", "--threshold", "0.2"])
    one = next(tmp_path.glob("d*/m=*/*/result.pt"))
    one.write_bytes(b"corrupted")
    with pytest.raises(RuntimeError, match="corrupted result"):
        main(args + ["--resume"])


def test_duplicate_dataset_keys_are_rejected(tmp_path):
    for suffix in ("a", "b"):
        (tmp_path / f"dag_data_d=6_s0=6_m=1_{suffix}.pt").touch()
    with pytest.raises(ValueError, match="Duplicate"):
        discover(tmp_path, [6], [1], [1], False)


@pytest.fixture(scope="module")
def historical_module():
    path = os.environ.get("SMNC_REFERENCE_MODULE")
    if not path:
        pytest.skip("Set SMNC_REFERENCE_MODULE for historical newv2 parity checks")
    spec = importlib.util.spec_from_file_location("smnc_historical_reference", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("head", ["smnc_final", "smnc_all"])
@pytest.mark.parametrize("gamma", [0., 1.])
def test_uploaded_newv2_head_and_gradient_parity(historical_module, head, gamma):
    ref = historical_module
    torch.manual_seed(31)
    z = (-2 + torch.randn(5, 5, dtype=torch.float64) * 0.3).requires_grad_()
    cfg = AblationConfig(cycle_head=head, smnc_gamma=gamma, head_dtype="float64")
    rc = ref.DagmaWGNewV2Config(mu_rel=0, cycle_head=head, smnc_gamma=gamma,
                               head_dtype="float64", smnc_logit_clip=0,
                               smnc_matmul_backend="stable_gemm")
    solver = ref.DagmaTorchLinearWGNewV2(5, work_device=torch.device("cpu"), verbose=False)
    ours = cycle_loss(z, cfg)
    _, _, theirs = solver._compute_head_and_losses_from_Z(z, rc)
    torch.testing.assert_close(ours, theirs, rtol=1e-12, atol=1e-14)
    go, = torch.autograd.grad(ours, (z,), retain_graph=True)
    gt, = torch.autograd.grad(theirs, (z,))
    torch.testing.assert_close(go, gt, rtol=1e-10, atol=1e-13)


def test_uploaded_newv2_short_training_parity(historical_module):
    ref = historical_module
    torch.manual_seed(19)
    x = torch.randn(96, 5, dtype=torch.float64)
    c = AblationConfig(T=2, s=(1., .9), warm_iter=10, max_iter=10,
                       checkpoint=10, lr=1e-3, head_dtype="float64")
    rc = ref.DagmaWGNewV2Config(
        T=c.T, s=c.s, mu_init=c.mu_init, mu_factor=c.mu_factor, warm_iter=c.warm_iter,
        max_iter=c.max_iter, lr=c.lr, checkpoint=c.checkpoint, tol=c.tol,
        lambda1=c.lambda1, w_threshold=0, mu_rel=0, mu_cycle=c.mu_cycle,
        mu_cycle_factor=c.mu_cycle_factor, cycle_every=c.cycle_every,
        z_init_offdiag=c.z_init_offdiag, w_bound=c.w_bound, tau_g=c.tau_g,
        smnc_logit_clip=0, cycle_head=c.cycle_head, head_dtype=c.head_dtype,
        smnc_gamma=c.smnc_gamma, smnc_matmul_backend=c.smnc_matmul_backend,
    )
    theirs = ref.DagmaTorchLinearWGNewV2(5, work_device=torch.device("cpu"), verbose=False).fit(x, rc)
    ours = LinearAblationSolver(c).fit(x)
    torch.testing.assert_close(ours, theirs, rtol=1e-9, atol=1e-11)
