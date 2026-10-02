"""Mirror predeclared long-budget checks for validation-selected boundary changes."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import json,hashlib,sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_study import run_phase

def main():
    base=Path('results/normalization_continuous_20260928_v1').resolve()
    boundary=Path('results/normalization_continuous_20260928_boundary').resolve()
    out=Path('results/normalization_continuous_20260928_boundary_budget').resolve()
    out.mkdir(exist_ok=False)
    original=json.loads((base/'selection.json').read_text())['selection']['chain']
    expanded=json.loads((boundary/'selection.json').read_text())['selection']['chain']
    changes=[m for m in ('closure_raw','smnc') if original[m]['alpha']!=expanded[m]['alpha']]
    assert changes==['closure_raw'],changes
    examples=json.loads((base/'test_results.json').read_text())
    tasks=[]
    for method in changes:
        alpha=expanded[method]['alpha']
        for b in (.4,.1):
            for seed in (200,201):
                previous=next(r for r in examples if r['family']=='chain' and r['strength']==b and r['seed']==seed and r['method']==method and r['alpha']==original[method]['alpha'])
                config=dict(previous['config']);config.update(warm_iter=20000,max_iter=10000,mu_cycle=alpha)
                data=base/'data'/'chain'/f'b_{b:.2f}'/f'seed_{seed}.npz'
                digest=hashlib.sha256(data.read_bytes()).hexdigest()
                assert digest==previous['data_sha256']
                target=out/'budget'/'chain'/f'b_{b:.2f}'/f'seed_{seed}'/f'{method}_a{alpha:g}'
                tasks.append(dict(phase='budget',family='chain',strength=b,seed=seed,method=method,alpha=alpha,config=config,data=str(data),data_sha256=digest,target=str(target)))
    source=Path(__file__).read_bytes();(out/'run_boundary_budget.py').write_bytes(source)
    manifest=dict(purpose='Mirror already specified b=0.4,0.1 and seeds 200,201 long-budget checks for method changed by validation-only boundary expansion. Primary and boundary selections remain fixed.',source_sha256=hashlib.sha256(source).hexdigest(),boundary_selection_sha256=hashlib.sha256((boundary/'selection.json').read_bytes()).hexdigest(),workers=4,tasks=tasks)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    result=run_phase(out,'budget',tasks,4)
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==manifest['source_sha256']
    status=dict(status='complete',budget=len(result),failed=sum(r['status']!='complete' for r in result))
    (out/'STATUS.json').write_text(json.dumps(status,indent=2))
    print('COMPLETE',status,flush=True)

if __name__=='__main__':
    main()
