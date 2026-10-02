#!/usr/bin/env python
"""Validation-only boundary expansion; original locked primary study is preserved."""
import os,sys,json,traceback
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
assert ROOT==Path('/scratch/sfeng51/SMNC_proj/CausalClosure').resolve()
sys.path.insert(0,str(Path(__file__).parent))
from run_study import run_phase,select,dump,digest,arm_key,write_csv

def main():
    base=ROOT/'results/normalization_continuous_20260928_v1'
    out=ROOT/'results/normalization_continuous_20260928_boundary'
    out.mkdir(exist_ok=False);(out/'source').mkdir();(out/'runtime').mkdir();os.environ['TMPDIR']=str(out/'runtime')
    manifest=json.loads((base/'manifest.json').read_text())
    original=json.loads((base/'selection.json').read_text())['selection']['chain']
    assert original['closure_raw']['alpha']==10 and original['smnc']['alpha']==10
    validation=json.loads((base/'validation_results.json').read_text())
    original_chain=[r for r in validation if r['family']=='chain']
    sources=[Path(__file__),Path(__file__).with_name('BOUNDARY_ADDENDUM.md')]
    for p in sources:(out/'source'/p.name).write_bytes(p.read_bytes())
    def task(phase,strength,seed,method,alpha):
        reference=next(r for r in original_chain if r['method']==method and r['alpha']==.1)
        cfg=reference['config'].copy();cfg['mu_cycle']=alpha
        data=base/'data'/'chain'/f'b_{strength:.2f}'/f'seed_{seed}.npz'
        assert data.exists()
        return dict(phase=phase,family='chain',strength=strength,seed=seed,method=method,alpha=alpha,
                    data=str(data),data_sha256=digest(data),config=cfg,
                    target=str(out/phase/'chain'/f'b_{strength:.2f}'/f'seed_{seed}'/arm_key(method,alpha)))
    dump(out/'manifest.json',dict(base=str(base),reason='Both chain weights selected the upper boundary 10; no test outcomes were used to trigger or choose the expansion.',
         added_alphas=[100.,1000.],validation_seeds=manifest['validation_seeds'],test_seeds=manifest['test_seeds'],
         workers=8,source_sha256={p.name:digest(p) for p in sources}))
    try:
        tasks=[task('validation',b,seed,m,a) for b in manifest['strengths'] for seed in manifest['validation_seeds'] for m in ('closure_raw','smnc') for a in (100.,1000.)]
        more=run_phase(out,'validation',tasks,8)
        selected,grid=select(original_chain+more,['chain'],manifest['strengths'],manifest['validation_seeds'],manifest['positive_alpha_grid']+[100.,1000.])
        dump(out/'selection.json',dict(locked_before_additional_test=True,selection=selected,validation_grid=grid))
        write_csv(out/'extended_validation_grid.csv',grid)
        changed=[m for m in ('closure_raw','smnc') if selected['chain'][m]['alpha']!=original[m]['alpha']]
        print('BOUNDARY_SELECTION',json.dumps(selected),'CHANGED',changed,flush=True)
        tests=[]
        if changed:
            tasks=[task('test',b,seed,m,selected['chain'][m]['alpha']) for b in manifest['strengths'] for seed in manifest['test_seeds'] for m in changed]
            tests=run_phase(out,'test',tasks,8)
        else: dump(out/'test_results.json',[])
        failures=sum(r['status']!='complete' for r in more+tests)
        dump(out/'STATUS.json',dict(status='complete' if not failures else 'complete_with_failures',validation=len(more),test=len(tests),failed=failures,
             changed_methods=changed,upper_boundary_selected=any(selected['chain'][m]['alpha']==1000. for m in ('closure_raw','smnc')),
             selection_sha256=digest(out/'selection.json')))
        print('BOUNDARY_COMPLETE',out,flush=True)
    except Exception:
        dump(out/'STATUS.json',dict(status='failed',error=traceback.format_exc()));raise
if __name__=='__main__':main()
