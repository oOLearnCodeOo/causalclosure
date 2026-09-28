from __future__ import annotations

import contextlib
import copy
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from unittest.mock import patch

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'experiments/new_hardgate'))
from new_hardgate_linear import (NewHardGateConfig,NewHardGateLinear,bernoulli_st,
    covariance_score,expected_bernoulli_score,in_logdet_domain)
import new_hardgate_linear as core
import run_new_hardgate as run


def short(**kwargs):
    return replace(NewHardGateConfig(),T=2,warm_iter=4,max_iter=5,log_every=3,**kwargs)


def make_x():
    gen=torch.Generator().manual_seed(710)
    x=torch.randn((64,4),dtype=torch.float64,generator=gen)
    x[:,1]+=0.8*x[:,0]; x[:,2]+=-0.7*x[:,1]
    return x


class GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_binary_forward_and_surrogate_backward(self):
        z=torch.tensor([-.6,.7],dtype=torch.float64,requires_grad=True)
        u=torch.tensor([.2,.9],dtype=torch.float64)
        h=bernoulli_st(z,u,.8)
        self.assertTrue(torch.equal(h,torch.tensor([0.,1.],dtype=torch.float64)))
        h.sum().backward()
        self.assertTrue(bool((z.grad>0).all()))

    def test_closed_edge_cannot_be_restored_by_weight(self):
        model=NewHardGateLinear(4,short())
        u=torch.full((2,4,4),.0001,dtype=torch.float64)
        with torch.no_grad(): model.M.fill_(4.)
        a,h=model.sample_adjacency(u)
        self.assertTrue(bool((h==0).all())); self.assertTrue(bool((a==0).all()))
        a.sum().backward()
        self.assertTrue(bool((model.M.grad==0).all()))

    def test_sampling_probability_does_not_depend_on_temperature(self):
        z=torch.tensor([-.8,.6],dtype=torch.float64)
        u=torch.rand((80000,2),generator=torch.Generator().manual_seed(9),dtype=torch.float64)
        h1=bernoulli_st(z,u,.2); h2=bernoulli_st(z,u,3.)
        self.assertTrue(torch.equal(h1,h2))
        self.assertTrue(torch.allclose(h1.mean(0),z.sigmoid(),atol=.006,rtol=0))

    def test_covariance_score_equals_sample_residual(self):
        x=make_x(); x=x-x.mean(0)
        a=torch.randn((3,4,4),dtype=torch.float64,generator=torch.Generator().manual_seed(9))*.1
        expected=(x-x@a).square().sum((-2,-1)).mean()/(2*len(x))
        self.assertTrue(torch.allclose(covariance_score(x.T@x/len(x),a),expected,atol=1e-12))

    def test_exact_bernoulli_expectation_and_gradient_by_enumeration(self):
        cov=torch.tensor([[2.,.4],[.4,1.]],dtype=torch.float64)
        w=torch.tensor([[0.,.7],[-.6,0.]],dtype=torch.float64,requires_grad=True)
        z=torch.tensor([[-30.,-.3],[.4,-30.]],dtype=torch.float64,requires_grad=True)
        p=z.sigmoid()*(1-torch.eye(2,dtype=torch.float64))
        exact=expected_bernoulli_score(cov,w,p)
        enum=0.
        for b1,b2 in itertools.product((0.,1.),repeat=2):
            mask=torch.tensor([[0.,b1],[b2,0.]],dtype=torch.float64)
            prob=(p[0,1] if b1 else 1-p[0,1])*(p[1,0] if b2 else 1-p[1,0])
            enum=enum+prob*covariance_score(cov,w*mask)
        self.assertTrue(torch.allclose(exact,enum,atol=1e-12))
        g1=torch.autograd.grad(exact,(w,z),retain_graph=True)
        g2=torch.autograd.grad(enum,(w,z))
        for a,b in zip(g1,g2): self.assertTrue(torch.allclose(a,b,atol=1e-12))

    def test_scaling_compensation_no_longer_preserves_expected_risk(self):
        cov=torch.eye(2,dtype=torch.float64)
        p1=torch.tensor([[0.,.8],[0.,0.]],dtype=torch.float64)
        p2=torch.tensor([[0.,.2],[0.,0.]],dtype=torch.float64)
        w1=torch.tensor([[0.,.625],[0.,0.]],dtype=torch.float64)
        w2=torch.tensor([[0.,2.5],[0.,0.]],dtype=torch.float64)
        self.assertTrue(torch.equal(w1*p1,w2*p2))
        self.assertGreater(float(expected_bernoulli_score(cov,w2,p2)),float(expected_bernoulli_score(cov,w1,p1)))

    def test_same_raw_closure_only_normalization_differs(self):
        model=NewHardGateLinear(4,short())
        _,_,loss=model.head._compute_head_and_losses_from_Z(model.Z,model.head_cfg)
        logp=model.head._logG_from_Z(model.Z,model.head_cfg)
        raw=model.head._smnc_scale_scores_from_logG(logp,model.head_cfg,normalize=False)
        expected=torch.nn.functional.softplus(raw[-1].diagonal()/4).mean()
        self.assertTrue(torch.equal(loss,expected))
        rawcfg=replace(model.head_cfg,smnc_gamma=0.)
        _,_,rawloss=model.head._compute_head_and_losses_from_Z(model.Z,rawcfg)
        self.assertTrue(torch.equal(rawloss,torch.nn.functional.softplus(raw[-1].diagonal()).mean()))

    def test_exact_backend_gradients_are_finite_at_d2(self):
        model=NewHardGateLinear(2,short(smnc_backend='exact'))
        obj,_=model.objective(torch.eye(2,dtype=torch.float64),1.,.1,1.)
        obj.backward()
        self.assertTrue(bool(torch.isfinite(model.Z.grad).all()))

    def test_head_dtype_is_actually_used(self):
        model=NewHardGateLinear(4,short(head_dtype='float32'))
        original=model.head._compute_head_and_losses_from_Z
        seen=[]
        def observe(z,c): seen.append(z.dtype); return original(z,c)
        with patch.object(model.head,'_compute_head_and_losses_from_Z',side_effect=observe):
            model.objective(torch.eye(4,dtype=torch.float64),1.,.1,1.)[0].backward()
        self.assertEqual(seen,[torch.float32])
        self.assertEqual(model.Z.grad.dtype,torch.float64)

    def test_initial_pairing_and_rng_isolation(self):
        global_before=torch.random.get_rng_state().clone()
        models=[NewHardGateLinear(4,short(variant=v)) for v in ('no_cycle','raw','normalized')]
        for model in models[1:]:
            self.assertTrue(torch.equal(model.M,models[0].M)); self.assertTrue(torch.equal(model.Z,models[0].Z))
        for model in models: model.fit(make_x())
        self.assertTrue(torch.equal(global_before,torch.random.get_rng_state()))

    def test_all_modes_update_both_branches(self):
        for mode,est in [('soft','st_bernoulli'),('hard','st_bernoulli'),('hard','exact_bernoulli')]:
            for variant in ('no_cycle','raw','normalized'):
                with self.subTest(mode=mode,est=est,variant=variant):
                    model=NewHardGateLinear(4,short(gate_mode=mode,fit_estimator=est,variant=variant))
                    oldM=model.M.detach().clone(); oldZ=model.Z.detach().clone()
                    model.fit(make_x())
                    self.assertTrue(model.completed)
                    self.assertFalse(torch.equal(model.M,oldM)); self.assertFalse(torch.equal(model.Z,oldZ))
                    self.assertEqual(model.records[-1]['updates'],9)
                    exp=model.export()
                    self.assertTrue(bool((exp['Wf'].abs()<model.cfg.w_bound).all()))
                    self.assertTrue(torch.equal(exp['A_hard'],exp['Wf']*exp['H']))
                    for key in ('P','H','Wf','A_hard','A_mean'): self.assertTrue(bool((exp[key].diag()==0).all()))

    def test_observation_does_not_change_training(self):
        cfg=short(); a=NewHardGateLinear(4,cfg); b=NewHardGateLinear(4,replace(cfg,log_every=1))
        def obs(row,arrays):
            arrays['M'].fill_(123.)  # exported arrays must not alias trainable tensors
        a.fit(make_x()); b.fit(make_x(),obs)
        self.assertTrue(torch.equal(a.M,b.M)); self.assertTrue(torch.equal(a.Z,b.Z))

    def test_domain_not_determinant_sign(self):
        bad=torch.zeros(4,4,dtype=torch.float64)
        bad[0,1]=bad[1,0]=bad[2,3]=bad[3,2]=2.
        self.assertGreater(float(torch.linalg.slogdet(torch.eye(4)-bad.square())[0]),0)
        self.assertFalse(in_logdet_domain(bad,1.))
        self.assertTrue(in_logdet_domain(bad*.1,1.))

    def test_retry_reuses_randomness_and_restores_optimizer(self):
        low=NewHardGateLinear(4,short(lr=1.5e-4)).fit(make_x())
        high=NewHardGateLinear(4,short(lr=3e-4))
        original=core.in_logdet_domain; calls=0
        def reject_first(a,s):
            nonlocal calls
            calls+=1
            if calls==3: return False  # stage checks are calls 1,2; first proposal 3
            return original(a,s)
        with patch.object(core,'in_logdet_domain',side_effect=reject_first): high.fit(make_x())
        self.assertTrue(torch.equal(low.M,high.M)); self.assertTrue(torch.equal(low.Z,high.Z))
        self.assertEqual(high.records[1]['rejected_proposals'],1)

    def test_output_zero_weight_does_not_equal_gate_structure(self):
        model=NewHardGateLinear(4,short(init_prob=.9))
        out=model.export()
        self.assertEqual(int(out['H'].sum()),12)
        self.assertEqual(int((out['A_hard']!=0).sum()),0)

    def test_invalid_configs(self):
        for kw in [dict(mc_samples=0),dict(init_prob=1.),dict(relaxation_tau=0.),dict(mu_cycle=0.),dict(s=[]),dict(head_dtype='bad')]:
            with self.subTest(kw=kw), self.assertRaises(ValueError): NewHardGateLinear(4,short(**kw))


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def fixture(self,root):
        data=root/'data'; data.mkdir()
        w=torch.zeros((4,4),dtype=torch.float64)
        for i,j in ((0,1),(1,2),(0,2),(2,3)): w[i,j]=.6
        torch.save(dict(X=make_x(),W_true=w,X_test=make_x()[:16],Order=torch.ones(4,4)),
                   data/'dag_data_d=4_s0=4_m=1_without_standardization_gauss_linear.pt')
        return data

    def args(self,data,out):
        return ['--data-dir',str(data),'--out-dir',str(out),'--device','cpu','--dims','4','--ers','1',
                '--seeds','1','--T','2','--warm-iter','3','--max-iter','4','--log-every','2','--threads','1']

    def test_full_cli_pairing_resume_and_corruption_detection(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp); data=self.fixture(root); out=root/'out'; args=self.args(data,out)
            run.main(args+['--gate-modes','hard','soft'])
            status=json.loads((out/'STATUS.json').read_text()); self.assertEqual(status['complete'],6)
            mp=next(out.glob('d*/hard_normalized/metrics.json')); old=mp.stat().st_mtime_ns
            run.main(args+['--gate-modes','hard','soft','--resume'])
            self.assertEqual(old,mp.stat().st_mtime_ns)
            with self.assertRaises(ValueError): run.main(args+['--resume','--lr','.1'])
            final=mp.parent/'final.npz'; final.write_bytes(b'bad')
            with self.assertRaises(ValueError): run.main(args+['--gate-modes','hard','soft','--resume'])

    def test_dry_run_creates_no_output_and_rejects_missing_cases(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp); data=self.fixture(root); out=root/'out'
            run.main(self.args(data,out)+['--dry-run']); self.assertFalse(out.exists())
            with self.assertRaises(ValueError): run.main(self.args(data,out)+['--seeds','1','2','--dry-run'])

    def test_failures_require_explicit_retry(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp); data=self.fixture(root); out=root/'out'; args=self.args(data,out)
            with patch.object(NewHardGateLinear,'fit',side_effect=RuntimeError('forced failure')):
                with self.assertRaises(RuntimeError): run.main(args)
            with self.assertRaises(RuntimeError): run.main(args+['--resume'])
            run.main(args+['--resume','--retry-failed'])
            self.assertTrue(any((out/'previous_attempts').iterdir()))
            self.assertEqual(json.loads((out/'STATUS.json').read_text())['complete'],3)

    def test_metrics_reversal_ties(self):
        truth=np.array([[0,1,0],[0,0,0],[0,0,0]],bool)
        pred=truth.T
        self.assertEqual(run.metrics(truth,pred)['shd'],2)
        self.assertAlmostEqual(run.average_precision(truth,np.ones((3,3))),1/6)


if __name__=='__main__': unittest.main()
