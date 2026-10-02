#!/usr/bin/env python
"""Run preregistered follow-ups; this command runs to completion without external polling."""
from __future__ import annotations
import os,sys,time,argparse,traceback,shutil,signal
import multiprocessing as mp
from pathlib import Path
sys.dont_write_bytecode=True
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
from engine import *

ARMS={'warmup':['baseline','raw_immediate','norm_immediate','raw_warm','norm_warm'],
      'cycles':['baseline','raw_warm','norm_warm','raw_matched_warm']}
THRESHOLDS=(.01,.03,.05,.1,.2)

def cases(smoke=False):
    warm=[dict(id=f'warm_{f}_{b:g}',experiment='warmup',family=f,strength=b) for f in ('chain','sparse_dag') for b in (.4,.1)]
    if smoke:warm=warm[:1]
    return warm+[dict(id='cycles_'+f,experiment='cycles',family=f,strength=.4) for f in ('mixed','single16')]

def configure(case,smoke):
    return asdict(AblationConfig(warm_iter=3 if smoke else 5000 if case['experiment']=='warmup' else 2500,
        max_iter=6 if smoke else 10000 if case['experiment']=='warmup' else 5000,
        checkpoint=3 if smoke else 1000,tol=-1.0,mu_cycle_factor=.1,head_dtype='float32' if case['experiment']=='warmup' else 'float64'))

def prepare_data(out,split,cc,seeds,smoke):
    records={}
    for c in cc:
        for seed in seeds:
            path=out/'data'/split/c['id']/f'seed_{seed}.npz';path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,**make_data(c,seed,120 if smoke else 2000))
            records[c['id'],seed]=(path,sha(path))
    return records

def task(out,phase,case,seed,arm,alpha,data,smoke,checkpoint=None):
    kind='raw_matched' if arm.startswith('raw_matched') else 'norm' if arm.startswith('norm') else 'raw' if arm.startswith('raw') else 'none'
    item=dict(phase=phase,case=case['id'],experiment=case['experiment'],family=case['family'],strength=case['strength'],seed=seed,
              arm=arm,alpha=alpha,kind=kind,delayed=arm.endswith('_warm'),data=str(data[0]),data_sha256=data[1],config=configure(case,smoke),
              target=str(out/phase/case['id']/f'seed_{seed}'/(arm+f'_a{alpha:g}')))
    item['config']['mu_cycle']=alpha
    item['config']['smnc_gamma']=1. if kind=='norm' else 0.
    if checkpoint is not None:
        p=Path(checkpoint['target'])/'fit.npz';item.update(checkpoint=str(p),checkpoint_sha256=sha(p))
    return item

def phase_run(out,name,tasks,workers):
    rows=[];dump(out/'STATUS.json',dict(status='RUNNING',phase=name,finished=0,total=len(tasks),pid=os.getpid(),host=os.uname().nodename))
    print('PHASE',name,'TASKS',len(tasks),flush=True)
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) as pool:
        futures=[pool.submit(worker,t) for t in tasks]
        for f in as_completed(futures):
            r=f.result();rows.append(r)
            dump(out/'STATUS.json',dict(status='RUNNING',phase=name,finished=len(rows),total=len(tasks),failed=sum(x['status']!='complete' for x in rows),pid=os.getpid(),host=os.uname().nodename))
            print(name,len(rows),'/',len(tasks),r['status'],r['case'],r['seed'],r['arm'],r['alpha'],flush=True)
            if r['status']!='complete':print(r.get('error','Unknown worker error'),flush=True)
    rows.sort(key=lambda r:(r['case'],r['seed'],r['arm'],r['alpha']))
    dump(out/(name+'_results.json'),rows);return rows

def choose(rows,cc,seeds,alphas):
    lookup={(r['case'],r['seed'],r['arm'],r['alpha']):r for r in rows};selection={};grid=[]
    for c in cc:
        selected={}
        for arm in ARMS[c['experiment']]:
            aa=[0.] if arm=='baseline' else [0.]+alphas
            if arm=='raw_matched_warm':aa=[selected['norm_warm']['alpha']]
            candidates=[]
            for alpha in aa:
                source_arm='baseline' if alpha==0 else arm
                rr=[lookup.get((c['id'],seed,source_arm,alpha)) for seed in seeds]
                eligible=all(r is not None and r['status']=='complete' for r in rr)
                if not eligible:
                    grid.append(dict(case=c['id'],arm=arm,alpha=alpha,threshold=None,eligible=False,validation_f1=None,validation_ap=None));continue
                for t in THRESHOLDS:
                    entry=dict(case=c['id'],arm=arm,alpha=alpha,threshold=t,eligible=True,
                        validation_f1=float(np.mean([threshold(r,t)['directed_f1'] for r in rr])),validation_ap=float(np.mean([r['directed_ap'] for r in rr])))
                    candidates.append(entry);grid.append(entry)
            if not candidates:raise RuntimeError(f'No eligible validation setting: {c["id"]} {arm}')
            best=min(candidates,key=lambda r:(-r['validation_f1'],-r['validation_ap'],r['alpha'],r['threshold']))
            selected[arm]={**best,'upper_boundary':bool(arm!='baseline' and best['alpha']==max(alphas))}
        selection[c['id']]=selected
    return selection,grid

def probe(out,smoke):
    rows=[]
    for c in [v for v in cases(smoke) if v['experiment']=='cycles']:
        d=make_data(c,9999,100);cfg=AblationConfig(head_dtype='float64')
        solver=FollowupSolver(cfg,d['x'],d['mask'],'norm',d['block'])
        for p in (.01,.1,.5):
            z=torch.full_like(solver.eye,math.log(p/(1-p)))
            raw,norm,gr,gn=solver.gradient_pair(z);ratio,zero=solver.match_ratio(gr,gn)
            cosine=float((gr*gn).sum()/(gr.norm()*gn.norm()))
            for k,length in enumerate((4,8,16)):
                ix=torch.as_tensor((d['block'][:,None]==k)&(d['block'][None,:]==k))
                rows.append(dict(case=c['id'],gate=p,length=length,raw_norm=float(gr[ix].norm()),normalized_norm=float(gn[ix].norm()),matched_raw_norm=float(gr[ix].norm())*ratio,global_cosine=cosine,global_ratio=ratio))
            if c['family']=='single16':assert abs(cosine-1)<1e-8
            np.testing.assert_allclose(float((gr*ratio).norm()),float(gn.norm()),rtol=1e-10,atol=0)
    csv_write(out/'gradient_probe.csv',rows)

def self_test():
    torch.set_num_threads(1)
    c=cases(True)[0];d=make_data(c,771,100)
    cfg=AblationConfig(warm_iter=3,max_iter=4,checkpoint=3,mu_cycle=0.,mu_cycle_factor=.1)
    old=LinearAblationSolver(cfg);a_old=old.fit(d['x']).numpy()
    new=FollowupSolver(cfg,d['x'],d['mask'],'none',d['block']);m,z=new.initial()
    m,z=new.stages(m,z,0,5,0.,False);np.testing.assert_array_equal(a_old,new.build(m,z)[0].numpy())
    common=FollowupSolver(cfg,d['x'],d['mask'],'none',d['block']);m,z=common.initial()
    common.diagnose(m,z,10.,1.,1.,'initial');assert common.diagnostics[-1]['data_gate_grad']==0
    assert common.diagnostics[-1]['norm_grad']>0
    m,z=common.stages(m,z,0,1,0.,False)
    for kind in ('raw','norm','raw_matched'):
        s=FollowupSolver(cfg,d['x'],d['mask'],kind,d['block']);a,b=s.stages(m.clone(),z.clone(),1,5,0.,True)
        np.testing.assert_array_equal(a_old,s.build(a,b)[0].numpy())
    for family in ('mixed','single16'):
        c=dict(experiment='cycles',family=family,strength=.4);d=make_data(c,771,100)
        assert (d['w']!=0).sum()==25 and d['back'].sum()==(3 if family=='mixed' else 1)
        s=FollowupSolver(AblationConfig(head_dtype='float64'),d['x'],d['mask'],'raw_matched',d['block']);m,z=s.initial()
        z.fill_(math.log(.1/.9));raw,norm,gr,gn=s.gradient_pair(z);ratio,zero=s.match_ratio(gr,gn)
        assert torch.count_nonzero(gr[s.mask==0])==0
        np.testing.assert_allclose(float((gr*ratio).norm()),float(gn.norm()),rtol=1e-10)
        if family=='single16':assert float((gr*gn).sum()/(gr.norm()*gn.norm()))>1-1e-8
        zv=z.clone().requires_grad_(True);actual,=torch.autograd.grad(s._head(zv),zv)
        torch.testing.assert_close(actual,gr*ratio,rtol=1e-10,atol=1e-14)
    edge=FollowupSolver(AblationConfig(head_dtype='float32'),d['x'],d['mask'],'norm',d['block'])
    m,z=edge.initial();z.fill_(-100.)
    edge.diagnose(m,z,1.,1.,1.,'underflow_diagnostic')
    assert abs(l2(torch.tensor([1e-200,0.],dtype=torch.float64))/1e-200-1)<1e-14
    print('SELF_TEST_PASS: baseline parity, exact shared checkpoints, zero-alpha parity, masks, gradient matching, single-cycle direction',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path);parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test();return
    if args.output is None:parser.error('--output is required')
    out=args.output.resolve()
    if not out.is_relative_to(ROOT/'results') or out==ROOT/'results':parser.error('Output must be a new folder under CausalClosure/results')
    if args.workers<1:parser.error('--workers must be positive')
    allocated=os.environ.get('SLURM_CPUS_PER_TASK')
    if allocated and args.workers>int(allocated):parser.error('Workers exceed SLURM allocation')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():parser.error('Existing run: choose a new output folder; no overwrite')
    with (out/'RUN.lock').open('x') as f:f.write(str(os.getpid()))
    started=time.time();all_rows=[]
    try:
        cc=cases(args.smoke);val=[9100] if args.smoke else [3100,3101,3102];test=[9200] if args.smoke else list(range(3200,3208))
        alphas=[.1] if args.smoke else [.1,1.,10.,100.]
        sources=list(Path(__file__).parent.glob('*.py'))+[Path(__file__).with_name('PROTOCOL.md'),ROOT/'experiments/component_ablation/smnc_linear_ablation.py',ROOT/'experiments/normalization_continuous/run_study.py',ROOT/'experiments/partial_observation/run_variable_subsets.py']
        hashes={str(p.relative_to(ROOT)):sha(p) for p in sources}
        (out/'source').mkdir()
        for p in sources:
            dest=out/'source'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
        manifest=dict(smoke=args.smoke,cases=cc,validation_seeds=val,test_seeds=test,positive_alphas=alphas,thresholds=THRESHOLDS,workers=args.workers,source_sha256=hashes,started=started,host=os.uname().nodename,python=sys.executable,slurm_job=os.environ.get('SLURM_JOB_ID'),versions=dict(torch=torch.__version__,numpy=np.__version__),configs={c['id']:configure(c,args.smoke) for c in cc})
        dump(out/'manifest.json',manifest);probe(out,args.smoke)
        for split,seeds in [('validation',val),('test',test)]:
            inputs=prepare_data(out,split,cc,seeds,args.smoke)
            warm_tasks=[task(out,split+'_warm',c,seed,'baseline',0.,inputs[c['id'],seed],args.smoke) for c in cc for seed in seeds]
            warms=phase_run(out,split+'_warm',warm_tasks,args.workers);all_rows+=warms
            if any(r['status']!='complete' for r in warms):raise RuntimeError('Common warmup failed; no branches will use partial checkpoints')
            cp={(r['case'],r['seed']):r for r in warms};jobs=[]
            for c in cc:
                for seed in seeds:
                    for arm in ARMS[c['experiment']]:
                        aa=([0.] if arm=='baseline' else alphas) if split=='validation' else [selection[c['id']][arm]['alpha']]
                        for alpha in aa:
                            if arm!='baseline' and alpha==0:continue
                            checkpoint=None if arm.endswith('_immediate') else cp[c['id'],seed]
                            jobs.append(task(out,split,c,seed,arm,alpha,inputs[c['id'],seed],args.smoke,checkpoint))
            rows=phase_run(out,split,jobs,args.workers);all_rows+=rows
            if split=='validation':
                selection,grid=choose(rows,cc,val,alphas)
                dump(out/'selection.json',dict(locked_before_test=True,selection=selection));selection_hash=sha(out/'selection.json');csv_write(out/'validation_grid.csv',grid)
            else:
                for c in cc:
                    for seed in seeds:
                        base=next(r for r in rows if r['case']==c['id'] and r['seed']==seed and r['arm']=='baseline')
                        for arm in ARMS[c['experiment']][1:]:
                            if selection[c['id']][arm]['alpha']==0:rows.append({**base,'arm':arm,'reused_baseline':True})
                dump(out/'test_results.json',rows)
        for p,value in hashes.items():assert sha(ROOT/p)==value,('Source changed during execution',p)
        assert sha(out/'selection.json')==selection_hash
        dump(out/'fit_counts.json',dict(actual_jobs=len(all_rows),failed_jobs=sum(r['status']!='complete' for r in all_rows)))
        from summarize import summarize,bundle
        summarize(out)
        failures=[r for r in all_rows if r['status']!='complete'];dump(out/'failures.json',failures)
        status=dict(status='COMPLETE_WITH_FAILURES' if failures else 'COMPLETE',actual_jobs=len(all_rows),failed_jobs=len(failures),elapsed_seconds=time.time()-started,selection_sha256=selection_hash,smoke=args.smoke)
        dump(out/'STATUS.json',status);bundle(out);(out/'DONE').write_text(status['status']+'\n');print('FINISHED',status,flush=True)
    except BaseException as exc:
        dump(out/'failures.json',[r for r in all_rows if r['status']!='complete'])
        dump(out/'STATUS.json',dict(status='INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'FAILED',error=traceback.format_exc(),elapsed_seconds=time.time()-started))
        print(traceback.format_exc(),flush=True);raise

if __name__=='__main__':main()
