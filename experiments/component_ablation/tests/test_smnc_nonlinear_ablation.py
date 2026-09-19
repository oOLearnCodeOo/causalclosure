"""CPU tests; optional original-newv2 and installed-official-package checks."""
import csv
import importlib.util
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import smnc_nonlinear_ablation as core
from smnc_nonlinear_ablation import (NonlinearConfig, NonlinearMLP, NonlinearSolver,
    cycle_loss, induced_probability, scale_scores, objective, variant_config, VARIANTS)
from run_smnc_nonlinear_ablation import discover, main, state_hash, summarize, writer_lock

torch.set_num_threads(1)


def small(**kw):
    return replace(NonlinearConfig(T=2, s=(1., 1.), hidden=4,
        warm_iter=5, max_iter=7, checkpoint=3), **kw)


def test_gamma_only_difference_and_real_nonlinear_decoder():
    raw, norm = [asdict(variant_config(small(), v)) for v in VARIANTS[1:]]
    assert [k for k in raw if raw[k] != norm[k]] == ['smnc_gamma']
    assert variant_config(small(), 'dagma').mu_cycle == 0
    m = NonlinearMLP(3, small())
    with torch.no_grad():
        m.fc1.weight.normal_(0, .2)
    x = torch.randn(40, 3, dtype=torch.float64)
    # Affine predictors have zero second finite difference; this MLP does not.
    assert (m(2*x) - 2*m(x) + m(torch.zeros_like(x))).abs().max() > 1e-6


def test_induced_adjacency_orientation_and_zero_export():
    m = NonlinearMLP(3, small())
    assert torch.count_nonzero(m.adjacency()) == 0
    with torch.no_grad():
        # target j=2, input i=0, first two hidden components 3 and 4 => norm 5
        w = m.fc1.weight.view(3, 4, 3)
        w[2, 0, 0], w[2, 1, 0] = 3, 4
    assert m.adjacency()[0, 2].item() == 5
    assert m.adjacency()[2, 0].item() == 0
    assert not any('gate' in k.lower() or k == 'Z' for k, _ in m.named_parameters())


@pytest.mark.parametrize('head', ['smnc_all', 'smnc_final'])
@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_head_backpropagates_into_network_and_normalizes_only_readout(head, dtype):
    torch.manual_seed(2)
    c = small(cycle_head=head, head_dtype=dtype)
    m = NonlinearMLP(5, c)
    with torch.no_grad():
        m.fc1.weight.normal_(0, .03)
    a = m.adjacency(head=True)
    p = induced_probability(a, c)
    raw, norm = scale_scores(p, c)
    raw0, norm0 = scale_scores(p, replace(c, smnc_gamma=0))
    torch.testing.assert_close(raw, raw0, atol=0, rtol=0)
    torch.testing.assert_close(raw0, norm0, atol=0, rtol=0)
    for k in range(len(raw)):
        torch.testing.assert_close(norm[k], raw[k] / 2**k, atol=0, rtol=0)
    grad, = torch.autograd.grad(cycle_loss(a, c), (m.fc1.weight,))
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize('backend', ['stable_gemm', 'exact'])
def test_absent_paths_no_artificial_cycles(backend):
    a = torch.zeros(5, 5, dtype=torch.float64)
    a[0, 1], a[1, 2], a[2, 3], a[3, 4] = .4, .3, .5, .2
    a.requires_grad_()
    loss = cycle_loss(a, small(smnc_matmul_backend=backend, head_dtype='float64'))
    grad, = torch.autograd.grad(loss, (a,))
    assert loss.item() == 0
    assert torch.isfinite(grad).all() and grad.abs().sum() == 0


def test_exact_and_stable_head_agree():
    torch.manual_seed(19)
    a = (.1 + .1 * torch.rand(5, 5, dtype=torch.float64)).requires_grad_()
    c = small(head_dtype='float64')
    l1, l2 = (cycle_loss(a, replace(c, smnc_matmul_backend=b)) for b in ['exact', 'stable_gemm'])
    torch.testing.assert_close(l1, l2, rtol=1e-12, atol=1e-14)
    g1, = torch.autograd.grad(l1, (a,), retain_graph=True)
    g2, = torch.autograd.grad(l2, (a,))
    torch.testing.assert_close(g1, g2, rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize('variant', VARIANTS)
def test_training_budget_identical_initialization_and_finite_output(variant):
    c = small()
    torch.manual_seed(18)
    initial = NonlinearMLP(4, c).state_dict()
    ihash = state_hash(initial)
    x = torch.randn(50, 4, dtype=torch.float64)
    solver = NonlinearSolver(variant_config(c, variant))
    a = solver.fit(x, initial)
    assert state_hash(initial) == state_hash(solver.initial_state) == ihash
    assert torch.isfinite(a).all() and torch.count_nonzero(a.diagonal()) == 0
    assert solver.total_updates == 12
    assert solver.closure_grad_evals == (0 if variant == 'dagma' else 12)
    assert len(solver.attempts) == 2 and all(r['success'] for r in solver.attempts)


def test_self_loop_exclusion_masks_forward_barrier_and_gradients():
    c = small(allow_self_loops=False)
    m = NonlinearMLP(3, c)
    with torch.no_grad():
        m.fc1.weight.normal_(0, .01)
    w = m.first_weights()
    assert all(torch.count_nonzero(w[j, :, j]) == 0 for j in range(3))
    assert torch.count_nonzero(m.adjacency_squared().diagonal()) == 0
    m(torch.randn(30, 3, dtype=torch.float64)).sum().backward()
    g = m.fc1.weight.grad.view(3, 4, 3)
    assert all(torch.count_nonzero(g[j, :, j]) == 0 for j in range(3))


def test_failed_stage_cannot_return_success(monkeypatch):
    c = small(max_retry=2)
    solver = NonlinearSolver(c)
    monkeypatch.setattr(core, 'in_domain', lambda *a, **kw: False)
    with pytest.raises(RuntimeError, match='stage 1 failed'):
        solver.fit(torch.randn(30, 3, dtype=torch.float64))
    assert len(solver.attempts) == 2
    assert solver.total_updates == 0


def test_nonfinite_training_raises_with_audit(monkeypatch):
    def bad(*args):
        return torch.tensor(float('nan')), {}
    monkeypatch.setattr(core, 'objective', bad)
    solver = NonlinearSolver(small())
    with pytest.raises(FloatingPointError):
        solver.fit(torch.randn(30, 3, dtype=torch.float64))
    assert solver.attempts[-1]['success'] is False


def test_nonlinear_discovery_filters_linear_and_all_data(tmp_path):
    for suffix in ['gauss_linear', 'gauss_nonlinear']:
        (tmp_path / f'dag_data_d=6_s0=6_m=1_{suffix}.pt').touch()
    (tmp_path / 'dag_data_d=8_s0=16_m=2_gauss_nonlinear.pt').touch()
    all_ = discover(tmp_path, '*nonlinear*.pt', [6], [1], [1], True)
    assert len(all_) == 2
    sub = discover(tmp_path, '*nonlinear*.pt', [6], [1], [1], False)
    assert len(sub) == 1
    (tmp_path / 'duplicate_d=6_s0=6_m=1_nonlinear.pt').touch()
    with pytest.raises(ValueError, match='Duplicate'):
        discover(tmp_path, '*nonlinear*.pt', [6], [1], [1], True)


def test_smoke_resume_and_guard_corruption(tmp_path):
    args = ['--smoke', '--device', 'cpu', '--out-dir', str(tmp_path)]
    assert main(args) == 0
    recs = [json.loads(p.read_text()) for p in tmp_path.glob('d*/m=*/*/metrics.json')]
    assert len(recs) == 3 and len({r['initial_state_sha256'] for r in recs}) == 1
    assert all(r['status'] == 'success' for r in recs)
    (tmp_path/'paired_summary.csv').unlink()
    assert main(args+['--resume']) == 0 and (tmp_path/'paired_summary.csv').exists()
    with pytest.raises(RuntimeError, match='identical manifest'):
        main(args+['--resume', '--threshold', '0.4'])
    rp = next(tmp_path.glob('d*/m=*/*/result.pt'))
    rp.write_bytes(b'bad')
    with pytest.raises(RuntimeError, match='Corrupted'):
        main(args+['--resume'])
    assert not (tmp_path/'.writer.lock').exists()


def test_lock_rejects_second_writer(tmp_path):
    with writer_lock(tmp_path):
        with pytest.raises(RuntimeError, match='locked'):
            with writer_lock(tmp_path):
                pass
    assert not (tmp_path/'.writer.lock').exists()


def test_invalid_dataset_is_counted(tmp_path):
    data = tmp_path/'data'
    data.mkdir()
    torch.save({'X': torch.ones(20, 6)}, data/'dag_data_d=6_s0=6_m=1_gauss_nonlinear.pt')
    out = tmp_path/'out'
    assert main(['--data-dir', str(data), '--out-dir', str(out), '--all-data', '--continue-on-error']) == 1
    status = json.loads((out/'run_status.json').read_text())
    assert status['failed'] == 3 and status['success'] == 0


def test_failed_pairs_not_mixed_with_successes(tmp_path):
    manifest = {'datasets': [dict(d=3,s0=3,er=1,m=m) for m in (1,2,3)], 'variants':['closure_raw','smnc']}
    def rec(m,v,shd, status='success'):
        r=dict(d=3,s0=3,er=1,m=m,variant=v,status=status)
        if status=='success':
            metric=dict(shd_directed_edgewise=shd,f1_dir=.5,is_dag=True)
            r.update(raw=metric,topk=metric,runtime_seconds=.1)
        return r
    summarize(tmp_path,manifest,[rec(1,'closure_raw',4),rec(1,'smnc',2),rec(2,'closure_raw',100),rec(2,'smnc',None,'failed')])
    with (tmp_path/'paired_summary.csv').open() as f:
        row=next(csv.DictReader(f))
    assert row['n_paired']=='1' and row['n_failed_pair']=='1' and row['n_pending_pair']=='1'
    assert float(row['dshd_improvement_mean'])==2
    assert row['dshd_improvement_std']==''


@pytest.fixture(scope='module')
def historical():
    path = os.environ.get('SMNC_NONLINEAR_REFERENCE_MODULE')
    if not path:
        pytest.skip('Set SMNC_NONLINEAR_REFERENCE_MODULE to enable historical checks')
    spec = importlib.util.spec_from_file_location('historical_nonlin', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def historical_config(ref, c):
    return ref.DagmaNonlinearNewV2Config(T=c.T,s=c.s,mu_init=c.mu_init,mu_factor=c.mu_factor,
        warm_iter=c.warm_iter,max_iter=c.max_iter,lr=c.lr,checkpoint=c.checkpoint,tol=c.tol,
        hidden=c.hidden,decoder_depth=c.decoder_depth,allow_self_loops=c.allow_self_loops,
        lambda_A_l1=c.lambda1,lambda_dec_l2=c.lambda2,mu_cycle=c.mu_cycle,
        mu_cycle_factor=c.mu_cycle_factor,smnc_gamma=c.smnc_gamma,smnc_logit_clip=c.smnc_logit_clip,
        head_dtype=c.head_dtype,cycle_scales='all' if c.cycle_head=='smnc_all' else (3,),verbose=False)


@pytest.mark.parametrize('gamma',[0.,1.])
@pytest.mark.parametrize('head',['smnc_all','smnc_final'])
def test_historical_head_and_gradient_parity(historical,gamma,head):
    c=small(smnc_gamma=gamma,cycle_head=head,head_dtype='float64',smnc_matmul_backend='legacy_clipped')
    r=historical.DagmaTorchNonlinearWGNewV2(5,torch.device('cpu'),verbose=False)
    rc=historical_config(historical,c)
    torch.manual_seed(22)
    a=(.1+.1*torch.rand(5,5,dtype=torch.float64)).requires_grad_()
    ours=cycle_loss(a,c)
    _,_,_,theirs=r._compute_head_terms_from_p(r._A_to_p(a,rc),rc,need_order=False,need_cycle=True)
    torch.testing.assert_close(ours,theirs,rtol=1e-12,atol=1e-14)
    go,=torch.autograd.grad(ours,(a,),retain_graph=True)
    gt,=torch.autograd.grad(theirs,(a,))
    torch.testing.assert_close(go,gt,rtol=1e-10,atol=1e-13)


@pytest.mark.parametrize('gamma',[0.,1.])
def test_historical_short_training_parity(historical,gamma):
    c=small(smnc_gamma=gamma,head_dtype='float64',smnc_matmul_backend='legacy_clipped')
    torch.manual_seed(21)
    initial=NonlinearMLP(5,c).state_dict()
    x=torch.randn(70,5,dtype=torch.float64)
    r=historical.DagmaTorchNonlinearWGNewV2(5,torch.device('cpu'),verbose=False)
    original_init=r._init_decoder
    def same_init(rc):
        original_init(rc)
        r.decoder.load_state_dict({k:initial['pair_mask' if k=='fc1_pair_mask' else k] for k in r.decoder.state_dict()})
    r._init_decoder=same_init
    r.fit(x,historical_config(historical,c))
    ours=NonlinearSolver(c)
    ours.fit(x,initial)
    for name,param in ours.model.named_parameters():
        torch.testing.assert_close(param,dict(r.decoder.named_parameters())[name],rtol=1e-10,atol=1e-12)


@pytest.mark.parametrize('seed',[2,19])
def test_official_package_short_training(seed):
    pytest.importorskip('dagma.nonlinear',reason='Official dagma package is not installed')
    c=variant_config(small(), 'dagma_official')
    torch.manual_seed(seed)
    initial=NonlinearMLP(4,c).state_dict()
    x=torch.randn(50,4,dtype=torch.float64)
    previous_dtype=torch.get_default_dtype()
    official,audit,_=core.fit_official_dagma(x,c,initial)
    matched=NonlinearSolver(c).fit(x,initial)
    torch.testing.assert_close(official,matched.cpu(),rtol=1e-9,atol=1e-11)
    assert audit['total_updates']==12
    assert torch.get_default_dtype()==previous_dtype


def test_official_rejects_unmatched_config():
    with pytest.raises(ValueError,match='requires'):
        core.validate_official_config(small())
    with pytest.raises(ValueError,match='fixes beta_1'):
        core.validate_official_config(small(mu_cycle=0,beta_1=.9))
