"""Reference-config replay tests; no real GPU or MPS service is required."""
import copy
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_linear_reference_ablation as replay
from run_smnc_linear_ablation import json_write

torch.set_num_threads(1)


def make_reference(tmp_path, mids=(1, 2)):
    root = tmp_path / 'reference'
    mod = replay.core_module()
    for m in mids:
        cfg = mod.DagmaWGNewV2Config(T=1, s=[1.], max_iter=4, warm_iter=4,
            checkpoint=4, tol=-1, lr=.001, mu_rel=0., mu_init=.3 if m == 1 else 10.,
            lambda1=.011 if m == 1 else .0325, z_init_offdiag=-5., mu_cycle=.1*m,
            mu_cycle_factor=.1, cycle_every=1, smnc_gamma=1., cycle_head='smnc_final',
            smnc_logit_clip=50., verbose=False)
        w = torch.zeros(4, 4, dtype=torch.float64)
        w[0,1], w[0,2], w[1,2], w[2,3] = .5, -.7, .6, .8
        gen = torch.Generator().manual_seed(m)
        x = torch.randn(50, 4, generator=gen, dtype=torch.float64) @ torch.linalg.inv(torch.eye(4)-w)
        data = tmp_path/f'dag_data_d=4_s0=4_m={m}_gauss_linear.pt'
        torch.save({'X':x, 'W_true':w, 'seed':m}, data)
        json_write(root/'policy'/'d4_s04_er1_result'/f'm={m}'/'metrics.json',
            dict(d=4,s0=4,er=1,m=m,seed=120+m,dataset_seed=m,dataset_path=str(data),
                 cfg_used=asdict(cfg),order_mode='none',dataset_order_mode='none',used_order=False,
                 raw=dict(shd_directed_edgewise=3,f1_dir=.8)))
    return root


@pytest.mark.parametrize('variant,field', [('bounded_wg','mu_cycle'),('closure_raw','smnc_gamma'),('smnc',None)])
def test_one_field_intervention_preserves_all_other_settings(tmp_path, variant, field):
    root = make_reference(tmp_path)
    args = replay.parse(['--reference-root',str(root),'--out-dir',str(tmp_path/'out'),'--device','cpu'])
    tasks = replay.discover(root, args)
    assert [t['cfg_reference']['lambda1'] for t in tasks] == [.011,.0325]
    for task in tasks:
        original = copy.deepcopy(task['cfg_reference'])
        _, used, changed = replay.derive_config(original,variant)
        assert changed == ([] if field is None else [field])
        assert task['cfg_reference'] == original
        assert used['z_init_offdiag'] == -5 and used['smnc_logit_clip'] == 50
        assert used['cycle_every'] == 1 and used['mu_cycle_factor'] == .1
        for k in original:
            if k != field: assert original[k] == used[k]


@pytest.mark.parametrize('problem', ['missing','extra','cue','not_normalized'])
def test_invalid_reference_is_not_silently_filled(tmp_path,problem):
    root = make_reference(tmp_path, (1,))
    ref = json.loads(next(root.rglob('metrics.json')).read_text())['cfg_used']
    if problem=='missing': del ref['lambda1']
    elif problem=='extra': ref['unknown_knob'] = 1
    elif problem=='cue': ref['mu_rel']=1
    else: ref['smnc_gamma']=0
    with pytest.raises(ValueError): replay.derive_config(ref,'bounded_wg')


def test_same_solver_reference_replay_matches_direct_call(tmp_path):
    root = make_reference(tmp_path,(1,))
    ref = json.loads(next(root.rglob('metrics.json')).read_text())
    cfg,_,_ = replay.derive_config(ref['cfg_used'],'smnc')
    x = torch.load(ref['dataset_path'],weights_only=True)['X']
    torch.manual_seed(ref['seed'])
    m, out = replay.fit_one(x,cfg)
    torch.manual_seed(ref['seed'])
    direct = replay.core_module().DagmaTorchLinearWGNewV2(4,torch.device('cpu'),dtype=torch.float64,verbose=False)
    expected=direct.fit(x,cfg)
    torch.testing.assert_close(out,expected,atol=0,rtol=0)
    torch.testing.assert_close(m.A_raw_est,direct.A_raw_est,atol=0,rtol=0)
    assert sum(a['success'] for a in m.attempts)==1


def test_duplicate_reference_policies_rejected(tmp_path):
    root=make_reference(tmp_path,(1,))
    path=next(root.rglob('metrics.json'))
    other=root/'other'/'d4_s04_er1_result'/'m=1'/'metrics.json'
    other.parent.mkdir(parents=True); other.write_bytes(path.read_bytes())
    args=replay.parse(['--reference-root',str(root),'--out-dir',str(tmp_path/'out')])
    with pytest.raises(ValueError,match='Multiple reference'):
        replay.discover(root,args)


def test_dry_run_and_forbidden_fixed_hyperparameter(tmp_path):
    root=make_reference(tmp_path)
    args=['--reference-root',str(root),'--out-dir',str(tmp_path/'out'),'--device','cpu']
    assert replay.main(args+['--dry-run'])==0
    assert not (tmp_path/'out').exists()
    with pytest.raises(SystemExit): replay.parse(args+['--lambda1','.04'])
    with pytest.raises(SystemExit): replay.parse(args+['--mps','on','--exclusive-gpu'])


def test_parallel_replay_resume_and_config_guard(tmp_path):
    root=make_reference(tmp_path)
    out=tmp_path/'out'
    args=['--reference-root',str(root),'--out-dir',str(out),'--device','cpu']
    assert replay.main(args)==0
    status=json.loads((out/'parallel_status.json').read_text())
    assert status['state']=='success'
    assert len({t['pid'] for t in status['tasks'].values()})==2
    recs=[json.loads(p.read_text()) for p in out.glob('*/d*_result/m=*/metrics.json')]
    assert len(recs)==4 and all(r['status']=='success' for r in recs)
    for r in recs:
        assert r['changed_cfg_fields']==(['mu_cycle'] if r['variant']=='bounded_wg' else ['smnc_gamma'])
        assert r['cfg_used']['lambda1']==(.011 if r['m']==1 else .0325)
        assert r['cfg_used']['head_dtype']=='float32'
    assert (out/'paired_summary.csv').exists()
    assert replay.main(args+['--resume'])==0
    rp=next(out.glob('*/d*_result/m=*/result.pt')); rp.write_bytes(b'corrupt')
    assert replay.main(args+['--resume'])!=0
    path=next(root.rglob('metrics.json'))
    ref=json.loads(path.read_text()); ref['cfg_used']['lambda1']=.123; json_write(path,ref)
    with pytest.raises(RuntimeError,match='NEW out-dir'): replay.main(args+['--resume'])


def test_unsuccessful_outer_stage_not_reported(monkeypatch,tmp_path):
    root=make_reference(tmp_path,(1,)); ref=json.loads(next(root.rglob('metrics.json')).read_text())
    cfg,_,_=replay.derive_config(ref['cfg_used'],'bounded_wg')
    cfg.max_retry=1
    cls=replay.core_module().DagmaTorchLinearWGNewV2
    monkeypatch.setattr(cls,'minimize',lambda self,m,z,**kw:(m,z,False,kw['lr']))
    with pytest.raises(RuntimeError,match='complete all outer stages'):
        replay.fit_one(torch.randn(50,4,dtype=torch.float64),cfg)
