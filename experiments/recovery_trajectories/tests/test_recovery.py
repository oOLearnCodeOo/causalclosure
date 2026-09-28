from __future__ import annotations
import contextlib
import dataclasses
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
from common import load_source,derive_config,cue_free,canonical,json_write,load_data,evaluate,discover
from record_training import train
from run_recovery import main,verify_fit
from analyze_recovery import analyze,cycle_metrics


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.modules={f:load_source(ROOT/'src',f) for f in ('linear','nonlinear')}

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.saved_dtype=torch.get_default_dtype()
        self.x=torch.tensor(np.random.default_rng(7).normal(size=(48,5)),dtype=torch.float64)

    def tearDown(self):
        torch.set_default_dtype(self.saved_dtype);self.temp.cleanup()

    def cfg(self,family):
        typ=self.modules[family][1]
        common=dict(T=2,warm_iter=7,max_iter=9,checkpoint=3,lr=.0003,mu_init=.3,
                    mu_factor=.1,mu_cycle=.1,mu_cycle_factor=.1,smnc_gamma=1.,
                    cycle_every=1,head_dtype='float32',verbose=False,tol=0.)
        if family=='linear':return typ(**common,mu_rel=0.,s=[1.,.9],cycle_head='smnc_final')
        return typ(**common,mu_order=0.,hidden=3,cycle_scales=[3],s=1.)

    def fixture(self,family):
        cfg=canonical(dataclasses.asdict(self.cfg(family)));data=self.root/(family+'.pt')
        b=np.triu(np.ones((5,5),bool),1);b[0,1]=b[0,2]=b[0,3]=b[0,4]=b[1,2]=False
        # Deliberately include oracle tensors; the loader must not forward them.
        torch.save(dict(X=self.x,W_true=torch.tensor(b),order_O=torch.ones(5,5),
                        order_M=torch.ones(5,5),seed=11),data)
        folder=self.root/family/'d5_s05_er1_result'/'m=1';folder.mkdir(parents=True)
        p=dict(d=5,s0=5,er=1,m=1,seed=42,dataset_seed=11,dataset_path=str(data),
               cfg_used=cfg,used_order=False,order_mode='none',dataset_order_mode='legacy',
               order_source='none',raw=dict(shd_directed_edgewise=5,f1_dir=.2))
        json_write(folder/'metrics.json',p)
        return self.root/family,p

    def test_exact_config_interventions(self):
        for family in self.modules:
            ref=canonical(dataclasses.asdict(self.cfg(family)))
            for v,key in [('decomp','mu_cycle'),('unnormalized','smnc_gamma'),('normalized',None)]:
                cfg,changed=derive_config(ref,family,v,self.modules[family][1])
                self.assertEqual(changed,[key] if key else [])
                for k in ref:
                    if k!=key:self.assertEqual(canonical(getattr(cfg,k)),ref[k])

    def test_refuse_missing_schema(self):
        for f in self.modules:
            ref=dataclasses.asdict(self.cfg(f));del ref['warm_iter']
            with self.assertRaises(ValueError):derive_config(ref,f,'normalized',self.modules[f][1])

    def test_refuse_wrong_family_and_no_cycle_reference(self):
        ref=dataclasses.asdict(self.cfg('linear'))
        with self.assertRaises(ValueError):derive_config(ref,'nonlinear','normalized',self.modules['nonlinear'][1])
        ref['mu_cycle']=0
        with self.assertRaises(ValueError):derive_config(ref,'linear','decomp',self.modules['linear'][1])

    def test_legacy_cue_guard(self):
        good=dict(used_order=False,order_mode='none',order_source='none',dataset_order_mode='legacy')
        cue_free(good,'nonlinear')
        for changes in ({'used_order':True},{'order_mode':'both'},{'order_source':'sampled'}):
            with self.assertRaises(ValueError):cue_free({**good,**changes},'nonlinear')
        with self.assertRaises(ValueError):cue_free({'dataset_order_mode':'legacy'},'linear')

    def test_signed_metrics_and_reversal(self):
        b=np.zeros((3,3),bool);b[0,1]=True
        a=np.zeros((3,3));a[0,1]=-.4
        self.assertEqual(evaluate(a,b,.3)['shd'],0)
        r=evaluate(a.T,b,.3);self.assertEqual((r['shd'],r['reversed_fp']),(2,1))
        a[:]=0;r=evaluate(a,b,0)
        self.assertEqual((r['predicted_edges'],r['shd']),(0,1));self.assertAlmostEqual(r['ap'],1/6)

    def test_ap_ties(self):
        b=np.zeros((3,3),bool);b[0,1]=b[0,2]=True
        a=np.ones((3,3));np.fill_diagonal(a,0)
        self.assertAlmostEqual(evaluate(a,b,.3)['ap'],2/6)

    def test_cycle_diagnostics(self):
        a=np.zeros((8,8));a[np.arange(8),(np.arange(8)+1)%8]=.5
        r=cycle_metrics(a,.1);self.assertEqual((r['cyclic_edges'],r['shortest8plus_edges'],r['max_scc']),(8,8,8))
        a[7,0]=0;self.assertEqual(cycle_metrics(a,.1)['cyclic_edges'],0)

    def test_load_data_ignores_cues(self):
        root,p=self.fixture('nonlinear');task=dict(dataset_path=p['dataset_path'],d=5,s0=5,dataset_seed=11)
        x,b=load_data(task,False);self.assertTrue(torch.equal(x,self.x));self.assertEqual(int(b.sum()),5)
        task['s0']=6
        with self.assertRaises(ValueError):load_data(task,False)

    def test_discovery_identity_missing_and_duplicate(self):
        root,p=self.fixture('linear');typ=self.modules['linear'][1]
        self.assertEqual(len(discover(root,'linear',[5],[1],[1],typ)),1)
        with self.assertRaises(ValueError):discover(root,'linear',[5],[1],[1,2],typ)
        dest=root/'other'/'d5_s05_er1_result'/'m=1'/'metrics.json';json_write(dest,p)
        with self.assertRaises(ValueError):discover(root,'linear',[5],[1],[1],typ)

    def test_original_solver_full_state_parity(self):
        for family in self.modules:
            mod,typ,base=self.modules[family]
            for dtype in (torch.float32,torch.float64):
                for variant in ('decomp','unnormalized','normalized'):
                    with self.subTest(family=family,dtype=dtype,variant=variant):
                        cfg,_=derive_config(dataclasses.asdict(self.cfg(family)),family,variant,typ)
                        torch.set_default_dtype(dtype);torch.manual_seed(42)
                        direct=(base(5,work_device=torch.device('cpu'),dtype=torch.float64,verbose=False)
                                if family=='linear' else base(5,device=torch.device('cpu'),dtype=torch.float64,verbose=False))
                        expected=direct.fit(self.x,cfg).clone();rng_after=torch.get_rng_state().clone()
                        torch.manual_seed(42)
                        rec,z=train(self.x,cfg,family,base,self.root/f'{family}_{dtype}_{variant}',3)
                        self.assertTrue(np.array_equal(expected.numpy(),z['A_thresholded']))
                        self.assertTrue(torch.equal(rng_after,torch.get_rng_state()))
                        if family=='linear':
                            self.assertTrue(np.array_equal(direct.M_est.numpy(),z['M']))
                            self.assertTrue(np.array_equal(direct.Z_est.numpy(),z['Z']))
                        else:
                            for k,v in direct.decoder.state_dict().items():
                                self.assertTrue(np.array_equal(v.numpy(),z['state__'+k]))
                        self.assertEqual(sum(a['status']=='success' for a in rec.attempts),2)
                        self.assertEqual(rec.attempts[-1]['update_proposals'],9)

    def test_all_parameters_remain_trainable(self):
        for family in self.modules:
            _,_,base=self.modules[family];torch.manual_seed(42)
            rec,z=train(self.x,self.cfg(family),family,base,self.root/family,2)
            with np.load(self.root/family/rec.rows[0]['file']) as init:
                keys=('M','Z') if family=='linear' else ('state__fc1.weight','state__fc2.0.weight')
                for k in keys:self.assertFalse(np.array_equal(init[k],z[k]),(family,k))

    def test_recording_interval_does_not_change_fit(self):
        for family in self.modules:
            _,_,base=self.modules[family];cfg=self.cfg(family);outputs=[]
            for every in (0,1,1000):
                torch.manual_seed(42);_,z=train(self.x,cfg,family,base,self.root/f'{family}_{every}',every);outputs.append(z)
            for key in outputs[0]:self.assertTrue(all(np.array_equal(outputs[0][key],x[key]) for x in outputs[1:]))

    def test_failed_linear_attempt_separate(self):
        _,_,base=self.modules['linear'];orig=base._inv_and_grad_h;count=[0]
        def once(model,*a,**kw):
            inv,grad,info=orig(model,*a,**kw);count[0]+=1
            if count[0]==1:info=torch.ones_like(info)
            return inv,grad,info
        with patch.object(base,'_inv_and_grad_h',once):
            rec,z=train(self.x,self.cfg('linear'),'linear',base,self.root/'linear',3)
        self.assertEqual([a['status'] for a in rec.attempts],['failed','success','success'])
        self.assertEqual(rec.attempts[0]['update_proposals'],0)

    def test_failed_nonlinear_attempt_separate(self):
        mod,_,base=self.modules['nonlinear'];orig=mod.DagmaMLP.h_func;count=[0]
        def once(model,*a,**kw):
            count[0]+=1
            return model.I.new_tensor(-1.) if count[0]==1 else orig(model,*a,**kw)
        with patch.object(mod.DagmaMLP,'h_func',once):
            rec,z=train(self.x,self.cfg('nonlinear'),'nonlinear',base,self.root/'nonlinear',3)
        self.assertEqual([a['status'] for a in rec.attempts],['failed','success','success'])

    def arguments(self,family,ref,out):
        return ['--family',family,'--reference-root',str(ref),'--out',str(out),
                '--device','cpu','--dims','5','--ers','1','--mids','1','--require-n','48',
                '--threads','1','--trace-every','3']

    def test_dry_run_and_n_guard(self):
        ref,_=self.fixture('linear');out=self.root/'out';args=self.arguments('linear',ref,out)
        with contextlib.redirect_stdout(io.StringIO()):main(args+['--dry-run'])
        self.assertFalse(out.exists());args[args.index('--require-n')+1]='10000'
        with self.assertRaises(ValueError):main(args+['--dry-run'])

    def test_cli_pairing_audit_resume_corruption(self):
        for family in self.modules:
            ref,_=self.fixture(family);out=self.root/(family+'_out');args=self.arguments(family,ref,out)
            with contextlib.redirect_stdout(io.StringIO()):main(args)
            rows=analyze(out);self.assertEqual(len(rows),3)
            self.assertEqual(len((out/'paired.csv').read_text().splitlines()),4)
            first=out/'d5_s05_er1_result'/'m=1'/'decomp';before=(first/'final.npz').stat().st_mtime_ns
            with contextlib.redirect_stdout(io.StringIO()):main(args+['--resume'])
            self.assertEqual(before,(first/'final.npz').stat().st_mtime_ns)
            index=json.loads((first/'trace_index.json').read_text());snapshot=first/index['snapshots'][0]['file']
            snapshot.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):verify_fit(first)

    def test_allscale_covscale_and_earlystop_parity(self):
        for family in self.modules:
            _,_,base=self.modules[family];cfg=self.cfg(family);cfg.tol=1e9
            if family=='linear':cfg.cycle_head='smnc_all';cfg.cov_scale=True
            else:cfg.cycle_scales='all'
            torch.manual_seed(91)
            direct=(base(5,work_device=torch.device('cpu'),dtype=torch.float64,verbose=False)
                    if family=='linear' else base(5,device=torch.device('cpu'),dtype=torch.float64,verbose=False))
            expected=direct.fit(self.x,cfg);torch.manual_seed(91)
            rec,z=train(self.x,cfg,family,base,self.root/family,1)
            self.assertTrue(np.array_equal(expected.numpy(),z['A_thresholded']))
            self.assertLess(rec.attempts[-1]['update_proposals'],cfg.max_iter)

    def test_retry_archives_incomplete_fit(self):
        ref,_=self.fixture('linear');out=self.root/'out';args=self.arguments('linear',ref,out)
        with contextlib.redirect_stdout(io.StringIO()):main(args)
        folder=out/'d5_s05_er1_result'/'m=1'/'decomp';mp=folder/'metrics.json'
        r=json.loads(mp.read_text());r['status']='interrupted';json_write(mp,r)
        with self.assertRaises(RuntimeError),contextlib.redirect_stdout(io.StringIO()):main(args+['--resume'])
        with contextlib.redirect_stdout(io.StringIO()):main(args+['--resume','--retry-failed'])
        self.assertEqual(verify_fit(folder)['status'],'success')
        self.assertEqual(len(list((out/'previous_attempts').iterdir())),1)

    def test_protocol_change_is_rejected(self):
        ref,_=self.fixture('linear');out=self.root/'out';args=self.arguments('linear',ref,out)
        with contextlib.redirect_stdout(io.StringIO()):main(args)
        args[args.index('--trace-every')+1]='2'
        with self.assertRaises(ValueError),contextlib.redirect_stdout(io.StringIO()):main(args+['--resume'])


if __name__=='__main__':unittest.main()
