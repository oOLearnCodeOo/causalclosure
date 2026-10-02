"""Nonlinear original-solver replay; real CPU subprocess tests, mocked MPS only."""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_nonlinear_reference_ablation as replay
from run_smnc_linear_ablation import digest_file, fingerprint, json_write


@pytest.fixture(autouse=True)
def precision():
    original = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    yield
    torch.set_default_dtype(original)


def config(**kwargs):
    args = dict(T=2, s=[1., 1.], hidden=3, warm_iter=3, max_iter=4,
                checkpoint=2, tol=-1, mu_order=0., mu_cycle=.1,
                smnc_gamma=1., verbose=False, hard_forbid_direct_from_order=True)
    args.update(kwargs)
    return replay.core_module().DagmaNonlinearNewV2Config(**args)


@pytest.fixture
def reference(tmp_path):
    ref = tmp_path / 'reference'
    data = tmp_path / 'datasets'
    data.mkdir()
    for mid in (1, 2):
        x = torch.tensor(np.random.default_rng(mid).normal(size=(32, 4)))
        w = torch.zeros(4, 4)
        for i, j in ((0, 1), (0, 2), (1, 2), (2, 3)):
            w[i, j] = .5
        path = data / f'dag_data_d=4_s0=4_m={mid}_gauss_nonlinear.pt'
        torch.save(dict(X=x, W_true=w, seed=100+mid), path)
        folder = ref / 'policy' / 'd4_s04_er1_result' / f'm={mid}'
        folder.mkdir(parents=True)
        cfg = config(lambda_A_l1=mid*.001, hidden=mid+2, mu_init=mid*.2,
                     mu_cycle=mid*.1, cycle_every=mid)
        payload = dict(d=4, s0=4, er=1, m=mid, seed=700+mid, dataset_seed=100+mid,
                       dataset_path=str(path), cfg_used=asdict(cfg), used_order=False,
                       order_mode='none', dataset_order_mode='none', order_source='none',
                       raw=dict(shd_directed_edgewise=4., f1_dir=.5, forbidden_direct_edge_rate=float('nan')),
                       topk=dict(shd_directed_edgewise=4., f1_dir=.5))
        (folder/'metrics.json').write_text(json.dumps(payload))
    return ref


def args_for(reference, out, *extra):
    return ['--reference-root', str(reference), '--out-dir', str(out), '--device', 'cpu', *extra]


@pytest.mark.parametrize('variant,field', [('no_cycle','mu_cycle'),('closure_raw','smnc_gamma'),('smnc',None)])
def test_only_expected_field_changes(variant, field):
    ref = asdict(config(mu_order=1.))
    cfg, used, changed = replay.derive_config(ref, variant)
    assert set(changed) == ({field} if field else set())
    assert used['mu_order'] == 1.
    assert used['hard_forbid_direct_from_order'] is True  # inert flag must NOT be rewritten
    assert used['cycle_scales'] == ref['cycle_scales']
    assert used['smnc_logit_clip'] == 50.
    for name in ref:
        if name != field:
            assert replay.canonical(ref[name]) == used[name]


@pytest.mark.parametrize('bad', ['schema','linear','gamma','detach','zero_cycle','nan'])
def test_invalid_training_reference_rejected(bad):
    r = asdict(config())
    if bad == 'schema': r.pop('head_dtype')
    if bad == 'linear': r['lambda1'] = r.pop('lambda_A_l1')
    if bad == 'gamma': r['smnc_gamma'] = 0
    if bad == 'detach': r['order_edge_detach'] = True
    if bad == 'zero_cycle': r['mu_cycle'] = 0
    if bad == 'nan': r['lr'] = float('nan')
    with pytest.raises(ValueError):
        replay.derive_config(r, 'closure_raw')


def test_per_sample_settings_and_optional_nan_metadata(reference, tmp_path):
    a = replay.parse(args_for(reference,tmp_path/'out'))
    tasks = replay.discover(a)
    assert len(tasks) == 2
    assert [t['cfg_reference']['hidden'] for t in tasks] == [3,4]
    assert [t['cfg_reference']['lambda_A_l1'] for t in tasks] == [.001,.002]
    assert all(t['reference_raw']['forbidden_direct_edge_rate'] is None for t in tasks)
    replay.canonical(tasks)


def test_inert_legacy_order_metadata_accepted_but_active_cues_rejected(reference, tmp_path):
    p = next(reference.rglob('metrics.json'))
    value = json.loads(p.read_text())
    value.update(dataset_order_mode='legacy', order_value=None, ord_stats={})
    p.write_text(json.dumps(value))
    args = replay.parse(args_for(reference, tmp_path/'out'))
    assert len(replay.discover(args)) == 2
    value['order_source'] = 'dataset_legacy'
    p.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='order/cue metadata'):
        replay.discover(args)


def test_duplicate_and_active_cues_rejected(reference, tmp_path):
    a = replay.parse(args_for(reference,tmp_path/'out'))
    p = next(reference.rglob('metrics.json'))
    value = json.loads(p.read_text())
    value['used_order'] = True
    p.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='used_order'):
        replay.discover(a)
    value['used_order'] = False
    p.write_text(json.dumps(value))
    dup = reference/'other_policy'/p.parent.parent.name/p.parent.name/'metrics.json'
    dup.parent.mkdir(parents=True)
    dup.write_text(p.read_text())
    with pytest.raises(ValueError, match='Duplicate'):
        replay.discover(a)


def test_dry_run_has_no_output_or_cuda_initialization(reference,tmp_path,monkeypatch):
    def forbidden(*a,**k): raise AssertionError('CUDA initialized during dry-run')
    monkeypatch.setattr(torch.cuda, 'init', forbidden)
    out = tmp_path/'out'
    assert replay.main(['--reference-root',str(reference),'--out-dir',str(out),
                        '--mps','on','--exclusive-gpu','--dry-run']) == 0
    assert not out.exists()


@pytest.mark.parametrize('variant', replay.VARIANTS)
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_original_solver_full_state_parity(variant,dtype):
    torch.set_default_dtype(dtype)
    cfg, _, _ = replay.derive_config(asdict(config()),variant)
    x = torch.tensor(np.random.default_rng(17).normal(size=(36,4)))
    torch.manual_seed(55)
    mod = replay.core_module()
    direct = mod.DagmaTorchNonlinearWGNewV2(4,torch.device('cpu'),dtype=torch.float64,verbose=False)
    expected = direct.fit(x,cfg,order_O=None,order_M=None)
    torch.manual_seed(55)
    model, result = replay.fit_one(x,cfg)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(model.W_mag_est,direct.W_mag_est,rtol=0,atol=0)
    for k,v in direct.decoder.state_dict().items():
        torch.testing.assert_close(model.decoder.state_dict()[k],v,rtol=0,atol=0)
    assert sum(a['success'] for a in model.attempts)==cfg.T
    assert model.order_forbid_mask is None


def test_unsuccessful_original_fit_cannot_be_reported_success(monkeypatch):
    mod = replay.core_module()
    monkeypatch.setattr(mod.DagmaTorchNonlinearWGNewV2,'minimize',lambda *a,**kw: False)
    with pytest.raises(RuntimeError,match='complete all outer'):
        replay.fit_one(torch.randn(16,3),config())


def test_cli_rejects_fixed_overrides_and_nested_output(reference,tmp_path):
    with pytest.raises(SystemExit):
        replay.parse(args_for(reference,tmp_path/'out','--lambda-A-l1','0.01'))
    with pytest.raises(SystemExit):
        replay.parse(args_for(reference,reference/'out'))
    with pytest.raises(SystemExit):
        replay.parse(args_for(reference,tmp_path/'out','--mps','on','--exclusive-gpu'))


def test_real_cpu_workers_resume_and_config_and_output_guards(reference,tmp_path):
    out = tmp_path/'out'
    argv = args_for(reference,out,'--variants',*replay.VARIANTS)
    assert replay.main(argv)==0
    status = json.loads((out/'parallel_status.json').read_text())
    assert status['state']=='success'
    assert len({r['pid'] for r in status['tasks'].values()})==3
    assert all(r['returncode']==0 for r in status['tasks'].values())
    count = json.loads((out/'run_status.json').read_text())
    assert count==dict(success=6,failed=0,pending=0)
    outputs=list(out.glob('*/d*_result/m=*/metrics.json'))
    assert len(outputs)==6
    for mid in (1,2):
        records=[json.loads(p.read_text()) for p in outputs if p.parent.name==f'm={mid}']
        assert len({r['initial_state_sha256'] for r in records})==1
        assert {r['cfg_used']['hidden'] for r in records}=={mid+2}
    pairs=(out/'paired_differences.csv').read_text()
    assert 'no_cycle,closure_raw' in pairs and 'closure_raw,smnc' in pairs
    (out/'paired_differences.csv').unlink()
    assert replay.main(argv+['--resume'])==0
    assert (out/'paired_differences.csv').read_text()==pairs
    with pytest.raises(RuntimeError,match='NEW out-dir'):
        replay.main(argv+['--resume','--threads','2'])
    corrupt=next(out.glob('smnc/d*_result/m=*/result.pt'))
    corrupt.write_bytes(b'bad result')
    assert replay.main(argv+['--resume'])==1


def test_reference_config_drift_is_rejected_on_resume(reference,tmp_path):
    out=tmp_path/'out'
    argv=args_for(reference,out,'--variants','closure_raw','--limit','1')
    assert replay.main(argv)==0
    p=next(reference.rglob('metrics.json'))
    value=json.loads(p.read_text());value['cfg_used']['lambda_A_l1']=.123
    p.write_text(json.dumps(value))
    with pytest.raises(RuntimeError,match='NEW out-dir'):
        replay.main(argv+['--resume'])


@pytest.mark.parametrize('membership_ok',[True,False])
def test_mps_verifies_actual_worker_before_training(tmp_path,monkeypatch,membership_ok):
    plan=dict(device='cuda',mps='existing')
    plan_path=tmp_path/'plan.json';json_write(plan_path,plan)
    spec=dict(plan=str(plan_path),control='fake-mps-control',ready=str(tmp_path/'ready.json'),
              start=str(tmp_path/'start'),startup_timeout=1.,variant='closure_raw',out_root=str(tmp_path))
    (tmp_path/'start').touch();sp=tmp_path/'spec.json';json_write(sp,spec)
    events=[]
    def verify(exe,env,pid):
        events.append(('verified_pid',pid))
        if not membership_ok: raise RuntimeError('MPS client not found')
        return 123
    monkeypatch.setitem(sys.modules,'run_parallel_ablation',types.SimpleNamespace(verify_membership=verify))
    monkeypatch.setattr(torch.cuda,'device_count',lambda:1)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda x:'Mock GPU')
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:True)
    monkeypatch.setattr(torch,'ones',lambda *a,**kw:types.SimpleNamespace(add_=lambda x:None))
    monkeypatch.setattr(replay,'run_variant',lambda *a:events.append(('trained',os.getpid())))
    monkeypatch.setattr(replay.signal,'signal',lambda *a:None)
    if membership_ok:
        replay.worker(sp)
        assert events==[('verified_pid',os.getpid()),('trained',os.getpid())]
        assert json.loads((tmp_path/'ready.json').read_text())['mps_verified'] is True
    else:
        with pytest.raises(RuntimeError,match='not found'): replay.worker(sp)
        assert not (tmp_path/'ready.json').exists()
        assert events==[('verified_pid',os.getpid())]


@pytest.mark.parametrize('mode',['on','existing'])
def test_launcher_delegates_mps_and_waits_before_cleanup(reference,tmp_path,monkeypatch,mode):
    out=tmp_path/'out';out.mkdir()
    argv=['--reference-root',str(reference),'--out-dir',str(out),'--mps',mode]
    if mode=='on': argv.append('--exclusive-gpu')
    args=replay.parse(argv)
    events=[]
    class Manager:
        def __init__(self,a,session):
            self.info={'mode':a.mps};self.executable='fake-control'
        def open(self): events.append('open');return dict(os.environ)
        def close(self): events.append('close')
    class Process:
        def __init__(self,cmd,**kw):
            self.spec=json.loads(Path(cmd[-1]).read_text());self.pid=100+len(events);self.returncode=None
            json_write(Path(self.spec['ready']),{'pid':self.pid,'mps_verified':True})
            events.append('spawn')
        def poll(self):
            if Path(self.spec['start']).exists(): self.returncode=0
            return self.returncode
        def wait(self): events.append('wait');return 0
        def terminate(self): self.returncode=-15
        def kill(self): self.returncode=-9
    monkeypatch.setitem(sys.modules,'run_parallel_ablation',types.SimpleNamespace(MpsSession=Manager))
    monkeypatch.setattr(replay.subprocess,'Popen',Process)
    plan=dict(datasets=[],variants=args.variants)
    assert replay.launch(args,out,plan)==0
    assert events==['open','spawn','spawn','wait','wait','close']
    assert all(r['preflight']['mps_verified'] for r in json.loads((out/'parallel_status.json').read_text())['tasks'].values())


def test_bad_dataset_records_failure_without_score(reference,tmp_path):
    out=tmp_path/'out'
    p=next(reference.rglob('metrics.json'))
    meta=json.loads(p.read_text())
    torch.save({'X':torch.zeros(5,4)},meta['dataset_path'])
    assert replay.main(args_for(reference,out,'--variants','closure_raw','--limit','1'))==1
    assert json.loads((out/'run_status.json').read_text())==dict(success=0,failed=1,pending=0)
    r=json.loads(next(out.glob('closure_raw/d*_result/m=*/metrics.json')).read_text())
    assert r['status']=='failed' and 'raw' not in r


def test_global_init_dtype_does_change_seeded_network_but_not_backbone_dtype():
    mod=replay.core_module()
    hashes=[]
    for dtype in (torch.float32,torch.float64):
        torch.set_default_dtype(dtype)
        torch.manual_seed(2)
        model=mod.DagmaMLP([4,3,1],dtype=torch.float64)
        assert all(p.dtype==torch.float64 for p in model.parameters())
        hashes.append(replay.state_hash(model.state_dict()))
    assert hashes[0]!=hashes[1]
