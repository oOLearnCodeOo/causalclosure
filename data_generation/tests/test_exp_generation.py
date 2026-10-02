import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import networkx as nx
import torch

HERE=Path(__file__).resolve().parents[1]

class ExpGenerationTests(unittest.TestCase):
    def run_cli(self,out,*extra,script='run_exp_data.py',ok=True):
        command=[sys.executable,str(HERE/script),'--out',str(out),'--dims','10','--ers','2','--mids','1','2','--n','32',*extra]
        result=subprocess.run(command,capture_output=True,text=True)
        if ok:
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        else:
            self.assertNotEqual(result.returncode,0,result.stdout+result.stderr)
        return result

    def load(self,root,family,m):
        return torch.load(root/f'exp_{family}'/f'dag_data_d=10_s0=20_m={m}_without_standardization_exp_{family}.pt',weights_only=True)

    def test_generation_pairing_and_reproducibility(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); both=root/'both'; separate=root/'separate'; cues=root/'cues'
            self.run_cli(both,'--workers','2')
            self.run_cli(separate,script='run_exp_linear.py')
            self.run_cli(separate,script='run_exp_nonlinear.py')
            self.run_cli(cues,'--sample-num','3')
            for m in [1,2]:
                linear=self.load(both,'linear',m); nonlinear=self.load(both,'nonlinear',m)
                self.assertTrue(torch.equal(linear['W_true'],nonlinear['W_true']))
                for family in ['linear','nonlinear']:
                    a=self.load(both,family,m); b=self.load(separate,family,m); c=self.load(cues,family,m)
                    self.assertEqual(a['X'].shape,(32,10)); self.assertEqual(a['X'].dtype,torch.float32)
                    self.assertTrue(torch.isfinite(a['X']).all()); self.assertEqual(int(a['W_true'].sum()),20)
                    self.assertTrue(nx.is_directed_acyclic_graph(nx.DiGraph(a['W_true'].numpy())))
                    for key in ['W_true','X']:
                        self.assertTrue(torch.equal(a[key],b[key]),(family,m,key))
                        self.assertTrue(torch.equal(a[key],c[key]),(family,m,key))
                    self.assertNotIn('G_obs',a); self.assertEqual(c['G_obs'].shape,(3,10,10))
                    self.assertEqual(c['Mask'].shape,(3,10,10))
                    roots=a['W_true'].sum(0)==0
                    self.assertTrue((a['X'][:,roots]>=0).all())
                self.assertTrue(torch.equal((linear['W_weighted']!=0).float(),linear['W_true']))
            self.assertFalse(torch.equal(self.load(both,'linear',1)['X'],self.load(both,'linear',2)['X']))
            self.run_cli(both,'--skip-existing')
            self.run_cli(both,ok=False)
            self.run_cli(both,'--skip-existing','--noise-scale','0.4',ok=False)
            p=next((both/'exp_linear').glob('*.pt'))
            with p.open('ab') as f: f.write(b'corrupt')
            result=self.run_cli(both,'--skip-existing',ok=False)
            self.assertIn('checksum',result.stderr)

    def test_dry_run_and_invalid_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'not_created'
            self.run_cli(out,'--dry-run')
            self.assertFalse(out.exists())
            self.run_cli(out,'--noise-scale','-1',ok=False)
            self.run_cli(out,'--mids','1','1',ok=False)
            self.assertFalse(out.exists())

if __name__=='__main__':
    unittest.main()
