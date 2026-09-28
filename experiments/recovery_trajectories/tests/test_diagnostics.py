from __future__ import annotations
import contextlib
import copy
import dataclasses
import io
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch

HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parents[1];sys.path.insert(0,str(HERE))
from common import canonical,json_write,load_source,state_hash,digest
from record_training import train
from run_recovery import main as run_main
from diagnostics import (structure_metrics,average_precision,export_masks,restore_model,
                         predict,fit_score,prediction_diagnostics,jacobian_rms,boundary_one_step)
from diagnose_recovery import evaluation_data,parser,analyze


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.modules={f:load_source(ROOT/'src',f) for f in ('linear','nonlinear')}

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.dtype=torch.get_default_dtype()
        self.x=torch.tensor(np.random.default_rng(72).normal(size=(48,5)),dtype=torch.float64)
        self.b=np.triu(np.ones((5,5),bool),1);self.b[0,1:]=False;self.b[1,2]=False

    def tearDown(self):
        torch.set_default_dtype(self.dtype);self.tmp.cleanup()

    def cfg(self,f):
        c=dict(T=2,warm_iter=4,max_iter=5,checkpoint=3,lr=.0003,mu_init=.3,
               mu_factor=.1,mu_cycle=.1,mu_cycle_factor=.1,smnc_gamma=1.,cycle_every=1,
               head_dtype='float32',verbose=False,tol=0.)
        if f=='linear':return self.modules[f][1](**c,mu_rel=0.,s=[1.,.9],cycle_head='smnc_final')
        return self.modules[f][1](**c,mu_order=0.,hidden=3,cycle_scales=[3],s=1.)

    def fixture(self,f):
        data=self.root/(f+'.pt');torch.save(dict(X=self.x,W_true=torch.tensor(self.b),seed=11),data)
        folder=self.root/f/'d5_s05_er1_result'/'m=1';folder.mkdir(parents=True)
        p=dict(d=5,s0=5,er=1,m=1,seed=42,dataset_seed=11,dataset_path=str(data),
            cfg_used=canonical(dataclasses.asdict(self.cfg(f))),used_order=False,order_mode='none',
            dataset_order_mode='legacy',order_source='none',raw=dict(shd_directed_edgewise=5,f1_dir=.2))
        json_write(folder/'metrics.json',p)
        args=['--family',f,'--reference-root',str(self.root/f),'--out',str(self.root/(f+'_out')),
              '--source-dir',str(ROOT/'src'),'--dims','5','--ers','1','--mids','1','--device','cpu',
              '--threads','1','--trace-every','1','--require-n','48']
        with contextlib.redirect_stdout(io.StringIO()):run_main(args)
        return self.root/(f+'_out'),data

    def test_skeleton_direction_and_scaling(self):
        a=np.zeros((3,3));b=a.astype(bool);b[0,1]=True
        a[0,1]=.6;a[1,0]=.2
        m=structure_metrics(a,b)
        self.assertAlmostEqual(m['skeleton_ap'],1.);self.assertAlmostEqual(m['direction_margin_mean'],.5)
        for key,value in structure_metrics(a*100,b).items():self.assertAlmostEqual(m[key],value)
        m=structure_metrics(a.T,b);self.assertAlmostEqual(m['direction_margin_mean'],-.5)
        m=structure_metrics(a*0,b);self.assertEqual(m['direction_zero_evidence_fraction'],1.)
        self.assertEqual(m['direction_correct_fraction'],0.)

    def test_ap_ties_and_monotonic_transform(self):
        y=np.array([1,0,1,0]);s=np.array([.8,.8,.2,.2])
        self.assertAlmostEqual(average_precision(y,s),.5)
        self.assertAlmostEqual(average_precision(y,s),average_precision(y,np.exp(s)))
        self.assertEqual(average_precision(np.zeros(4),s),0.)

    def test_fixed_budgets_do_not_invent_zero_edges(self):
        a=np.zeros((5,5));a[0,1]=-.3;a[2,3]=.3
        rows=list(export_masks(a,0.,(.2,4.),None))
        self.assertEqual(rows[0][3].sum(),2);self.assertTrue(rows[1][4])
        self.assertEqual(rows[2][3].sum(),2)
        self.assertFalse(any(np.diag(r[3]).any() for r in rows))

    def test_linear_prediction_extraction_formula(self):
        cfg=self.cfg('linear');base=self.modules['linear'][2]
        a=np.zeros((5,5));a[0,1]=.8;a[2,3]=.2
        g=np.full((5,5),.5);z=np.log(g/(1-g));m=np.arctanh(a/(cfg.w_bound*g));np.fill_diagonal(z,cfg.z_diag)
        arrays=dict(A=a,M=m,Z=z);ctx=dict(cov=(self.x.T@self.x/len(self.x)).numpy(),covariance_scale=np.asarray(1.))
        model=restore_model(base,cfg,'linear',arrays,context=ctx);cfg.w_threshold=.3
        rows,_=prediction_diagnostics(model,cfg,'linear',arrays,self.x,self.b,())
        expected=np.mean((self.x.numpy()@(a-np.where(abs(a)>=.3,a,0.)))**2)
        self.assertAlmostEqual(rows[0]['extraction_mse'],expected)
        self.assertEqual(rows[0]['self_removal_prediction_mse'],0.)
        self.assertTrue(np.array_equal(jacobian_rms(model,self.x,'linear',arrays),abs(a)))

    def test_nonlinear_mask_and_self_inputs_separated(self):
        cfg=self.cfg('nonlinear');base=self.modules['nonlinear'][2]
        model=base(5,device=torch.device('cpu'),dtype=torch.float64,verbose=False);model._init_decoder(cfg)
        with torch.no_grad():model.decoder.fc1.weight.normal_(std=.3)
        arr={'A':model.decoder.fc1_to_adj_tensor().detach().numpy().copy()};np.fill_diagonal(arr['A'],0.)
        arr.update({'state__'+k:v.detach().numpy().copy() for k,v in model.decoder.state_dict().items()})
        model=restore_model(base,cfg,'nonlinear',arr)
        before=state_hash(model.decoder.state_dict());cfg.w_threshold=99
        rows,_=prediction_diagnostics(model,cfg,'nonlinear',arr,self.x,self.b,())
        self.assertGreater(rows[0]['self_removal_prediction_mse'],0.)
        self.assertEqual(before,state_hash(model.decoder.state_dict()));self.assertEqual(rows[0]['selected_edges'],0)
        out=predict(model,arr,'nonlinear',self.x,np.zeros((5,5),bool))
        self.assertTrue(torch.allclose(out,out[:1].expand_as(out)))

    def test_fit_score_matches_source_loss_in_both_modes(self):
        cfg=self.cfg('nonlinear');y=self.x+.7
        model=self.modules['nonlinear'][2](5,device=torch.device('cpu'),dtype=torch.float64)
        for mode in ('mse','log_mse'):
            cfg.data_loss=mode
            self.assertAlmostEqual(fit_score(y,self.x,'nonlinear',cfg),float(model._data_loss(y,self.x,cfg)))

    def test_jacobian_matches_finite_difference_and_batching(self):
        cfg=self.cfg('nonlinear');model=self.modules['nonlinear'][2](5,device=torch.device('cpu'),dtype=torch.float64)
        model._init_decoder(cfg)
        with torch.no_grad():model.decoder.fc1.weight.normal_(std=.15)
        x=self.x[:3];j=jacobian_rms(model,x,'nonlinear',{},batch_size=1)
        k=jacobian_rms(model,x,'nonlinear',{},batch_size=3)
        self.assertTrue(np.allclose(j,k,atol=1e-13))
        finite=np.empty((5,5));eps=1e-5
        with torch.no_grad():
            for i in range(5):
                xp=x.clone();xm=x.clone();xp[:,i]+=eps;xm[:,i]-=eps
                derivative=(model.decoder(xp)-model.decoder(xm))/(2*eps)
                finite[i]=torch.sqrt((derivative**2).mean(0)).numpy()
        self.assertTrue(np.allclose(j,finite,rtol=1e-7,atol=1e-10))
        self.assertTrue(all(p.grad is None for p in model.decoder.parameters()))

    def test_restore_does_not_consume_rng(self):
        f='nonlinear';cfg=self.cfg(f);base=self.modules[f][2]
        model=base(5,device=torch.device('cpu'),dtype=torch.float64);model._init_decoder(cfg)
        arrays={'A':model.decoder.fc1_to_adj_tensor().detach().numpy()};np.fill_diagonal(arrays['A'],0.)
        arrays.update({'state__'+k:v.detach().numpy() for k,v in model.decoder.state_dict().items()})
        rng=torch.get_rng_state().clone();dt=torch.get_default_dtype()
        restore_model(base,cfg,f,arrays,initialization_dtype='float64')
        self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertEqual(dt,torch.get_default_dtype())

    def test_evaluation_train_is_not_labeled_heldout(self):
        path=self.root/'data.pt';torch.save(dict(X=self.x),path)
        task=dict(dataset_path=str(path),d=5,seed=43)
        a,ix,meta=evaluation_data(task,self.x,max_rows=7)
        self.assertEqual(meta['evaluation_label'],'train_diagnostic_NOT_heldout')
        _,iy,_=evaluation_data(task,self.x,max_rows=7);self.assertTrue(np.array_equal(ix,iy));self.assertEqual(len(a),7)
        with self.assertRaises(ValueError):evaluation_data(task,self.x,mode='test')
        torch.save(dict(X=self.x,X_test=self.x),path)
        with self.assertRaises(ValueError):evaluation_data(task,self.x,mode='test')

    def test_evaluation_uses_actual_test_without_changing_training(self):
        path=self.root/'data.pt';test=self.x[:16]+10;torch.save(dict(X=self.x,X_test=test),path)
        task=dict(dataset_path=str(path),d=5,seed=43)
        a,_,meta=evaluation_data(task,self.x,max_rows=0)
        self.assertTrue(torch.equal(a,test));self.assertEqual(meta['evaluation_label'],'embedded_X_test_NOT_used_by_fit')

    def test_boundary_one_step_matches_native_next_snapshot(self):
        for f in self.modules:
            base=self.modules[f][2];cfg=self.cfg(f)
            for v in ('decomp','unnormalized','normalized'):
                cc=copy.deepcopy(cfg)
                if v=='decomp':cc.mu_cycle=0.
                if v=='unnormalized':cc.smnc_gamma=0.
                folder=self.root/(f+v);rec,arrays=train(self.x,cc,f,base,folder,1)
                att=rec.attempts[1];start=next(r for r in rec.rows if r['attempt']==2 and r['phase']=='start')
                after=next(r for r in rec.rows if r['attempt']==2 and r['local_updates']==1)
                with np.load(folder/start['file']) as z:a0={k:z[k] for k in z.files}
                with np.load(folder/after['file']) as z:a1={k:z[k] for k in z.files}
                context=None
                if f=='linear':
                    with np.load(folder/'training_context.npz') as z:context={k:z[k] for k in z.files}
                _,_,got,info=boundary_one_step(base,self.modules[f][1],dataclasses.asdict(cfg),f,a0,att,self.x,context,v)
                self.assertTrue(np.array_equal(got['A'],a1['A']),(f,v))
                self.assertAlmostEqual(info['mu_cycle'],0. if v=='decomp' else .01)
                keys=('M','Z') if f=='linear' else [k for k in a1 if k.startswith('state__')]
                for k in keys:self.assertTrue(np.array_equal(got[k],a1[k]),(f,v,k))

    def test_cli_full_diagnostics_resume_and_no_mutation(self):
        for f in self.modules:
            out,data=self.fixture(f);before=digest(data)
            options=['--out',str(out),'--device','cpu','--threads','1','--max-rows','16',
                     '--jacobian','--jacobian-rows','3','--one-step','--one-step-stages','2','--oracle-topk']
            with contextlib.redirect_stdout(io.StringIO()):g,s,t=analyze(parser().parse_args(options))
            self.assertEqual(len(g),30);self.assertEqual(len(s),12);self.assertEqual(len(t),3)
            self.assertTrue(all(r['status']=='success' for r in t));self.assertEqual(before,digest(data))
            self.assertTrue(all(r['evaluation_label']=='train_diagnostic_NOT_heldout' for r in s))
            with contextlib.redirect_stdout(io.StringIO()):g2,s2,t2=analyze(parser().parse_args(options+['--resume']))
            self.assertEqual((g,s,t),(g2,s2,t2))
            p=next((out/'diagnostics_v2'/'records').rglob('arrays.npz'));p.write_bytes(b'bad')
            with self.assertRaises(ValueError),contextlib.redirect_stdout(io.StringIO()):
                analyze(parser().parse_args(options+['--resume']))


if __name__=='__main__':unittest.main()
