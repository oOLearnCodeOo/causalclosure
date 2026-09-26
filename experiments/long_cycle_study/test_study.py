"""Run: python -m unittest discover -s experiments/long_cycle_study -p 'test_*.py' -v"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import design as d
import run_study as r

class DesignTests(unittest.TestCase):
    def test_motif_lengths_and_dag(self):
        for motif in ('single','overlap','disjoint'):
            for length in (4,8,16):
                b,qs,paths=d.make_graph(32,length,motif,51)
                self.assertEqual(len(d.topological_order(b)),32)
                a=b.astype(float)*.7
                for q in qs: a[q]=.4
                for q in qs: self.assertEqual(d.shortest_cycle(a,q),length)
                self.assertEqual(len(paths),1 if motif=='single' else 2)
                self.assertTrue(all(len(p)==length for p in paths))
    def test_permutation_and_repeat(self):
        b,q,p=d.make_graph(32,16,'overlap',7)
        b2,q2,p2=d.make_graph(32,16,'overlap',7)
        np.testing.assert_array_equal(b,b2); self.assertEqual(q,q2)
        self.assertEqual(p,p2); self.assertTrue(np.tril(b).any())
    def test_shortcut_detection(self):
        a=np.zeros((8,8)); a[np.arange(7),np.arange(1,8)]=.7; a[7,0]=.4
        self.assertEqual(d.shortest_cycle(a,(7,0)),8)
        a[0,7]=.5; self.assertEqual(d.shortest_cycle(a,(7,0)),2)
        a[7,0]=0; self.assertIsNone(d.shortest_cycle(a,(7,0)))
    def test_feasibility(self):
        with self.assertRaises(ValueError): d.make_graph(8,8,'disjoint',1)
        with self.assertRaises(ValueError): d.make_graph(8,0,'er',1,8)
    def test_signed_directed_metrics(self):
        b=np.array([[0,1],[0,0]],bool); a=np.array([[0,-.5],[0,0.]])
        self.assertEqual(d.metrics(b,a)['shd'],0)
        self.assertEqual(d.metrics(b,a.T)['shd'],2)
        self.assertEqual(d.metrics(b,np.zeros_like(a))['shd'],1)
    def test_ap_ties(self):
        b=np.zeros((4,4),bool);b[0,1]=True
        self.assertAlmostEqual(d.average_precision(b,np.ones((4,4))),1/12)
    def test_teacher_and_wg_state(self):
        b,qs,_=d.make_graph(16,8,'single',1)
        for family in ('linear','nonlinear'):
            x,xt,t=d.make_data(b,family,100,1)
            self.assertEqual(x.shape,(100,16));self.assertTrue(np.isfinite(xt).all())
            a,i=d.initial_arrays(b,qs,t,family,.4)
            if family=='linear':
                g=1/(1+np.exp(-i['Z'])); actual=5*np.tanh(i['M'])*g
            else: actual=np.linalg.norm(i['w1'],axis=1).T
            np.testing.assert_allclose(actual,a,atol=1e-12)
    def test_reference_empty_paths_grad(self):
        x=torch.full((4,4),-1e30,dtype=torch.float64,requires_grad=True)
        out=d.exact_logmatmul(x,x,.1); out.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all());self.assertEqual(x.grad.abs().sum().item(),0.)
    def test_reference_gradcheck(self):
        torch.manual_seed(0);x=torch.randn(3,3,dtype=torch.float64,requires_grad=True)
        y=torch.randn(3,3,dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x,y:d.exact_logmatmul(x,y,.1),(x,y)))

class RunnerTests(unittest.TestCase):
    def cli(self,root,*extra):
        return ['--out',str(root),'--d','8','--lengths','4','--n','32','--steps','3',
                '--log-every','1','--seeds','1',*extra]
    def test_dry_run_no_output(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)/'out'; self.assertEqual(r.main(self.cli(out,'--dry-run')),0)
            self.assertFalse(out.exists())
    def test_controlled_resume_and_corruption(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)/'out';cmd=self.cli(out)
            self.assertEqual(r.main(cmd),0)
            status=json.loads((out/'status.json').read_text());self.assertEqual(status['completed_fits'],4)
            self.assertEqual(r.main(cmd+['--resume']),0)
            with self.assertRaises(RuntimeError): r.main(cmd+['--resume','--mu-cycle','.2'])
            rp=next(out.glob('*/smnc/result.json'));obj=json.loads(rp.read_text());obj['metrics']['shd']=999
            rp.write_text(json.dumps(obj))
            with self.assertRaises(RuntimeError): r.main(cmd+['--resume'])
    def test_reference_backend_runs(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(r.main(self.cli(Path(t)/'out','--head','reference')),0)
    def test_source_observer_parity_er(self):
        for family in ('linear','nonlinear'):
            with tempfile.TemporaryDirectory() as t:
                out=Path(t)/'out'; cmd=self.cli(out,'--mode','er','--stages','2','--er','1','--families',family)
                self.assertEqual(r.main(cmd),0)
                folder=next(p for p in out.iterdir() if p.is_dir())
                data=np.load(folder/'data.npz'); row=json.loads((folder/'smnc/result.json').read_text())
                modules=r.load_sources(Path(__file__).resolve().parents[2]/'src')
                torch.set_num_threads(1);torch.set_default_dtype(torch.float32);torch.manual_seed(100001)
                if family=='linear':
                    cfg=modules[0].DagmaWGNewV2Config(**row['config'])
                    model=modules[0].DagmaTorchLinearWGNewV2(8,torch.device('cpu'),verbose=False)
                    model.fit(torch.tensor(data['X'],dtype=torch.float64),cfg);a=model.A_raw_est
                else:
                    cfg=modules[1].DagmaNonlinearNewV2Config(**row['config'])
                    model=modules[1].DagmaTorchNonlinearWGNewV2(8,torch.device('cpu'),verbose=False)
                    model.fit(torch.tensor(data['X'],dtype=torch.float64),cfg);a=model.W_mag_est
                with np.load(folder/'smnc/final.npz') as saved: np.testing.assert_array_equal(saved['A'],a.numpy())
    def test_failure_not_success(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)/'out'
            with patch.object(r,'run_one',side_effect=RuntimeError('injected failure')):
                self.assertEqual(r.main(self.cli(out)),1)
            s=json.loads((out/'status.json').read_text())
            self.assertEqual(s['completed_fits'],0);self.assertEqual(s['paired'],0);self.assertEqual(len(s['failures']),4)

if __name__=='__main__': unittest.main()
