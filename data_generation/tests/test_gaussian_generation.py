from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest
import torch
import networkx as nx

SCRIPT=Path(__file__).resolve().parents[1]/'run_gaussian_data.py'

class GaussianGenerationTests(unittest.TestCase):
    def run_cli(self,out,*extra,ok=True):
        p=subprocess.run([sys.executable,str(SCRIPT),'--out',str(out),'--dims','10','--ers','2','--mids','1','2','--n','128',*extra],capture_output=True,text=True)
        if ok: self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        else: self.assertNotEqual(p.returncode,0)
        return p

    def test_gaussian_pairing_parallel_and_task_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); a=root/'a'; b=root/'b'
            self.run_cli(a,'--workers','2')
            tasks=root/'tasks.json'; tasks.write_text(json.dumps([{'d':10,'er':2,'m':2},{'d':10,'er':2,'m':1}]))
            self.run_cli(b,'--task-file',str(tasks),'--workers','1')
            for m in [1,2]:
                graphs=[]
                for family in ['linear','nonlinear']:
                    rel=Path('gauss_'+family)/f'dag_data_d=10_s0=20_m={m}_without_standardization_gauss_{family}.pt'
                    x=torch.load(a/rel,weights_only=True); y=torch.load(b/rel,weights_only=True)
                    self.assertTrue(torch.equal(x['X'],y['X'])); self.assertTrue(torch.equal(x['W_true'],y['W_true']))
                    self.assertEqual(x['config']['noise_type'],'gauss'); self.assertTrue(x['config']['noise_centered'])
                    self.assertEqual(x['X'].shape,(128,10)); self.assertTrue(torch.isfinite(x['X']).all())
                    self.assertEqual(int(x['W_true'].sum()),20); self.assertTrue(nx.is_directed_acyclic_graph(nx.DiGraph(x['W_true'].numpy())))
                    roots=x['W_true'].sum(0)==0; values=x['X'][:,roots]
                    self.assertTrue((values<0).any()); self.assertTrue((values>0).any()); self.assertLess(abs(float(values.mean())),0.08)
                    graphs.append(x['W_true'])
                self.assertTrue(torch.equal(*graphs))
            self.run_cli(a,'--skip-existing')
            self.run_cli(a,'--skip-existing','--noise-scale','0.3',ok=False)
            tasks.write_text(json.dumps([{'d':10,'er':2,'m':3}]))
            self.run_cli(root/'invalid','--task-file',str(tasks),ok=False)

if __name__=='__main__': unittest.main()
