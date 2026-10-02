#!/usr/bin/env python
"""Controlled normalization study: locked validation tuning and paired held-out tests."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time, traceback
from pathlib import Path
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor, as_completed
ROOT=Path(__file__).resolve().parents[2]
if ROOT!=Path('/scratch/sfeng51/SMNC_proj/CausalClosure').resolve():
    raise RuntimeError('Only the authorized CausalClosure folder is supported')
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
sys.path.insert(0,str(ROOT/'experiments/partial_observation'))
sys.path.insert(0,str(ROOT/'experiments/component_ablation'))
import numpy as np
import torch
from run_variable_subsets import metrics, sem_cov, is_dag, write_csv
from smnc_linear_ablation import AblationConfig, LinearAblationSolver, variant_config, cycle_loss

def dump(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def dataset(family,seed,strength,samples=2000,nodes=8):
    rng=np.random.default_rng(np.random.SeedSequence([seed,17 if family=='chain' else 29]))
    base=np.zeros((nodes,nodes))
    if family=='chain':
        base[np.arange(nodes-1),np.arange(1,nodes)]=rng.choice([-1.,1.],nodes-1)
    else:
        src,dst=np.triu_indices(nodes,1)
        chosen=rng.choice(len(src),size=min(12,len(src)),replace=False)
        base[src[chosen],dst[chosen]]=rng.choice([-1.,1.],len(chosen))*rng.uniform(.8,1.2,len(chosen))
    eps=rng.normal(size=(samples,nodes));perm=rng.permutation(nodes)
    w=base*strength;x=eps.copy()
    for j in range(nodes): x[:,j]+=x[:,:j]@w[:j,j]
    x=x[:,perm];w=w[np.ix_(perm,perm)];eps=eps[:,perm]
    np.testing.assert_allclose(x@(np.eye(nodes)-w),eps,atol=1e-12,rtol=1e-12)
    assert is_dag(w!=0)
    cov=sem_cov(w,np.ones(nodes));nonroots=np.flatnonzero((w!=0).any(0))
    signal=np.maximum(np.diag(cov)-1,0)
    return dict(x=x,w=w,eps=eps,permutation=perm,cov=cov,
                mean_parent_r2=float(np.mean(signal[nonroots]/np.diag(cov)[nonroots])))

def arm_key(method,alpha): return method+('_a'+format(alpha,'.6g').replace('.','p') if method!='bounded_wg' else '')

def prepare_task(out,phase,family,strength,seed,method,alpha,warm,max_iter,samples):
    data_dir=out/'data'/family/f'b_{strength:.2f}'
    data_dir.mkdir(parents=True,exist_ok=True)
    data_path=data_dir/f'seed_{seed}.npz'
    if not data_path.exists(): np.savez_compressed(data_path,**dataset(family,seed,strength,samples))
    target=out/phase/family/f'b_{strength:.2f}'/f'seed_{seed}'/arm_key(method,alpha)
    cfg=AblationConfig(warm_iter=warm,max_iter=max_iter,mu_init=10.,mu_factor=.1,
                      mu_cycle=alpha,mu_cycle_factor=.1,lambda1=.01,checkpoint=1000)
    return dict(phase=phase,family=family,strength=strength,seed=seed,method=method,alpha=alpha,
                data=str(data_path),data_sha256=digest(data_path),target=str(target),config=asdict(cfg))

def fit_one(task):
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1: torch.set_num_interop_threads(1)
    path=Path(task['target']);path.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    result={k:task[k] for k in ('phase','family','strength','seed','method','alpha','data_sha256')}
    result['target']=str(path)
    try:
        data=np.load(task['data']);cfg=variant_config(AblationConfig(**task['config']),task['method'])
        torch.manual_seed(task['seed'])
        solver=LinearAblationSolver(cfg,device='cpu')
        a=solver.fit(data['x']).cpu().numpy()
        assert np.isfinite(a).all() and np.count_nonzero(solver.A_init.cpu().numpy())==0
        base,thresholds=metrics(data['w'],a)
        wmask=data['w']!=0;offdiag=~np.eye(len(a),dtype=bool)
        np.savez_compressed(path/'fit.npz',estimate=a,weight=solver.W_est.cpu().numpy(),gate=solver.G_est.cpu().numpy())
        dump(path/'trace.json',dict(history=solver.history,attempts=solver.attempts))
        result.update(status='complete',config=asdict(cfg),updates=solver.total_updates,
            closure_grad_evals=solver.closure_grad_evals,seconds=time.perf_counter()-start,
            max_abs_estimate=float(abs(a).max()),mean_abs_true_estimate=float(abs(a)[wmask].mean()),
            mean_abs_reverse_estimate=float(abs(a)[wmask.T].mean()),collapsed=bool(abs(a).max()<1e-6),
            mean_parent_r2=float(data['mean_parent_r2']),true_edges=int(wmask.sum()),
            last_trace=solver.history[-1] if solver.history else None,thresholds=thresholds,**base)
    except Exception:
        result.update(status='failed',seconds=time.perf_counter()-start,error=traceback.format_exc())
    dump(path/'metrics.json',result)
    return result

def run_phase(out,phase,tasks,workers):
    result=[]
    print('PHASE',phase,'JOBS',len(tasks),flush=True)
    dump(out/'STATUS.json',dict(status='running',phase=phase,finished=0,total=len(tasks),failed=0))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending=[pool.submit(fit_one,task) for task in tasks]
        for future in as_completed(pending):
            item=future.result();result.append(item)
            dump(out/'STATUS.json',dict(status='running',phase=phase,finished=len(result),total=len(tasks),
                 failed=sum(r['status']!='complete' for r in result)))
            print(f"{phase} {len(result)}/{len(tasks)} {item['status']} {item['family']} b={item['strength']} seed={item['seed']} {arm_key(item['method'],item['alpha'])} AP={item.get('directed_ap',-1):.4f}",flush=True)
    dump(out/(phase+'_results.json'),result)
    return result

def select(validation,families,strengths,seeds,alphas):
    if any(r['phase']!='validation' or r['seed'] not in seeds for r in validation):
        raise ValueError('Only declared validation seeds may be used for selection')
    selection={};grid=[]
    expected=len(strengths)*len(seeds)
    for family in families:
        chosen={}
        for method in ('bounded_wg','closure_raw','smnc'):
            candidates=[]
            for alpha in ([0.] if method=='bounded_wg' else alphas):
                rr=[r for r in validation if r['family']==family and r['method']==method and r['alpha']==alpha]
                eligible=len(rr)==expected and all(r['status']=='complete' for r in rr)
                mean=float(np.mean([r['directed_ap'] for r in rr])) if eligible else None
                grid.append(dict(family=family,method=method,alpha=alpha,eligible=eligible,
                                 count=len(rr),mean_validation_ap=mean))
                if eligible: candidates.append((mean,alpha,rr))
            if not candidates: raise RuntimeError(f'No complete validation candidate: {family}/{method}')
            candidates.sort(key=lambda item:(-item[0],item[1]))
            score,alpha,rr=candidates[0]
            threshold_scores=[]
            for threshold in (.01,.03,.05,.1,.2):
                value=float(np.mean([next(t['directed_f1'] for t in r['thresholds'] if t['threshold']==threshold) for r in rr]))
                threshold_scores.append((value,threshold))
            threshold_scores.sort(key=lambda item:(-item[0],item[1]))
            chosen[method]=dict(alpha=alpha,validation_ap=score,threshold=threshold_scores[0][1],
                                validation_f1=threshold_scores[0][0])
        selection[family]=chosen
    return selection,grid

def cycle_probe(out):
    torch.set_num_threads(1);rows=[];m=16
    for length in (2,4,8,16):
        src=np.arange(length);dst=(src+1)%length
        for gate in (.01,.1,.5):
            for gamma in (0.,1.):
                z=torch.full((m,m),-80.,dtype=torch.float64)
                z[src,dst]=float(np.log(gate/(1-gate)));z.requires_grad_(True)
                cfg=AblationConfig(smnc_gamma=gamma,head_dtype='float64')
                loss=cycle_loss(z,cfg);gradient,=torch.autograd.grad(loss,z)
                rows.append(dict(nodes=m,cycle_length=length,gate=gate,gamma=gamma,
                    loss=float(loss.detach()),cycle_edge_gradient_norm=float(torch.linalg.vector_norm(gradient[src,dst]))))
    write_csv(out/'cycle_gradient_probe.csv',rows)

def self_test():
    for family in ('chain','sparse_dag'):
        for seed in range(3):
            prev=None
            for b in (.8,.4,.2,.1):
                data=dataset(family,seed,b,100)
                assert np.count_nonzero(data['w'])==(7 if family=='chain' else 12)
                if prev is not None:
                    np.testing.assert_array_equal(data['eps'],prev['eps'])
                    np.testing.assert_allclose(data['w']/b,prev['w']/prev['b'])
                prev=data|{'b':b}
    try: select([dict(phase='test',seed=200)],[],[],[100],[.1])
    except ValueError: pass
    else: raise AssertionError('Selection must reject test records')
    c0=asdict(variant_config(AblationConfig(mu_cycle=.1,mu_cycle_factor=.1),'closure_raw'))
    c1=asdict(variant_config(AblationConfig(mu_cycle=.1,mu_cycle_factor=.1),'smnc'))
    assert [k for k in c0 if c0[k]!=c1[k]]==['smnc_gamma']
    print('SELF_TEST_PASS: SEM identity, graph DAGs, coupled strengths, no test selection, gamma-only ablation',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=False)
    parser.add_argument('--workers',type=int,default=24)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test: self_test();return
    families=['chain','sparse_dag'];strengths=[.8,.4,.2,.1]
    validation_seeds=[100,101,102];test_seeds=list(range(200,208));alphas=[.01,.1,1.,10.]
    warm,max_iter,samples=5000,10000,2000
    if args.smoke:
        families=['chain'];strengths=[.4];validation_seeds=[900];test_seeds=[901];alphas=[.1]
        warm,max_iter,samples=100,100,100
    assert not set(validation_seeds)&set(test_seeds)
    if not 1<=args.workers<=32: parser.error('workers must be between 1 and 32')
    out=(args.output or ROOT/'results'/('normalization_continuous_'+time.strftime('%Y%m%d_%H%M%S'))).resolve()
    if not out.is_relative_to((ROOT/'results').resolve()): parser.error('Output must stay inside CausalClosure/results')
    out.mkdir(parents=True,exist_ok=False);(out/'runtime').mkdir();(out/'source').mkdir()
    os.environ['TMPDIR']=str(out/'runtime');os.environ['MPLCONFIGDIR']=str(out/'runtime/matplotlib')
    sources=[Path(__file__),ROOT/'experiments/component_ablation/smnc_linear_ablation.py',
        ROOT/'experiments/partial_observation/run_variable_subsets.py',Path(__file__).with_name('PROTOCOL.md')]
    hashes={str(p.resolve().relative_to(ROOT)):digest(p) for p in sources}
    for p in sources: (out/'source'/p.name).write_bytes(p.read_bytes())
    manifest=dict(nodes=8,samples=samples,families=families,strengths=strengths,validation_seeds=validation_seeds,
        test_seeds=test_seeds,positive_alpha_grid=alphas,anchor_alpha=.1,workers=args.workers,
        warm_iter=warm,max_iter=max_iter,source_sha256=hashes,python=sys.version,torch=torch.__version__,numpy=np.__version__,
        slurm_job=os.environ.get('SLURM_JOB_ID'),noise='independent Gaussian N(0,1); no input standardization',
        selection='per graph family, pooled validation AP across strengths; lowest alpha breaks exact ties',
        primary='paired held-out directed AP: tuned normalized minus tuned raw; seed-cluster bootstrap CI',smoke=args.smoke)
    dump(out/'manifest.json',manifest)
    print('RUN',out,'WORKERS',args.workers,flush=True)
    try:
        tasks=[]
        for family in families:
            for strength in strengths:
                for seed in validation_seeds:
                    for method in ('bounded_wg','closure_raw','smnc'):
                        for alpha in ([0.] if method=='bounded_wg' else alphas):
                            tasks.append(prepare_task(out,'validation',family,strength,seed,method,alpha,warm,max_iter,samples))
        validation=run_phase(out,'validation',tasks,args.workers)
        selection,grid=select(validation,families,strengths,validation_seeds,alphas)
        dump(out/'selection.json',dict(locked_before_test=True,selection=selection,validation_grid=grid))
        selection_hash=digest(out/'selection.json')
        write_csv(out/'validation_grid.csv',grid)
        print('LOCKED_SELECTION',json.dumps(selection),flush=True)
        tasks=[]
        for family in families:
            for strength in strengths:
                for seed in test_seeds:
                    arms={('bounded_wg',0.)}
                    for method in ('closure_raw','smnc'):
                        arms.add((method,selection[family][method]['alpha']))
                        arms.add((method,.1))
                    for method,alpha in sorted(arms):
                        tasks.append(prepare_task(out,'test',family,strength,seed,method,alpha,warm,max_iter,samples))
        test=run_phase(out,'test',tasks,args.workers)
        assert digest(out/'selection.json')==selection_hash
        budget=[]
        if not args.smoke:
            tasks=[]
            for family in families:
                for strength in (.4,.1):
                    for seed in test_seeds[:2]:
                        for method in ('bounded_wg','closure_raw','smnc'):
                            alpha=selection[family][method]['alpha']
                            tasks.append(prepare_task(out,'budget',family,strength,seed,method,alpha,20000,10000,samples))
            budget=run_phase(out,'budget',tasks,args.workers)
        cycle_probe(out)
        for relative,expected in hashes.items():
            if digest(ROOT/relative)!=expected: raise RuntimeError(f'Source changed during run: {relative}')
        assert digest(out/'selection.json')==selection_hash
        failed=sum(r['status']!='complete' for r in validation+test+budget)
        dump(out/'STATUS.json',dict(status='complete' if not failed else 'complete_with_failures',
             validation=len(validation),test=len(test),budget=len(budget),failed=failed,selection_sha256=selection_hash))
        print('COMPLETE',out,'FAILED',failed,flush=True)
    except Exception:
        dump(out/'STATUS.json',dict(status='failed',error=traceback.format_exc()))
        raise

if __name__=='__main__': main()
