#!/usr/bin/env python3
"""New hard-gate recovery on existing linear .pt SEM data, with optional soft control.

No graph construction, truth initialization, order cues, or hidden threshold tuning.
--resume skips verified complete fits; it does not restore an interrupted Adam run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time
import traceback
from dataclasses import asdict, fields, replace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from new_hardgate_linear import NewHardGateConfig, NewHardGateLinear, covariance_score


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def json_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def npz_write(path: Path, arrays: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f, **{k: v.detach().cpu().numpy() if torch.is_tensor(v) else v for k,v in arrays.items()})
    temp.replace(path)


def state_hash(arrays: dict) -> str:
    h = hashlib.sha256()
    for k in ('M','Z'):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def is_dag(b: np.ndarray) -> bool:
    deg = b.sum(0).astype(int); queue = list(np.flatnonzero(deg == 0)); seen = 0
    while queue:
        i = queue.pop(); seen += 1
        for j in np.flatnonzero(b[i]):
            deg[j] -= 1
            if deg[j] == 0: queue.append(int(j))
    return seen == len(b)


def average_precision(truth: np.ndarray, scores: np.ndarray) -> float:
    off = ~np.eye(len(truth), dtype=bool)
    y = truth[off].astype(int); s = scores[off]
    if not y.sum(): return 0.
    order = np.argsort(-s, kind='stable'); y=y[order]; s=s[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s)-1]
    tp = np.cumsum(y)[ends]; rec = tp/y.sum()
    return float(np.sum(np.diff(np.r_[0.,rec])*tp/(ends+1)))


def metrics(truth: np.ndarray, pred: np.ndarray) -> dict:
    b=np.asarray(pred != 0).copy(); np.fill_diagonal(b,False)
    tp=int((truth & b).sum()); fp=int((~truth & b).sum()); fn=int((truth & ~b).sum())
    return dict(shd=fp+fn, f1=2*tp/max(2*tp+fp+fn,1), tp=tp,fp=fp,fn=fn,
                edges=int(b.sum()), is_dag=is_dag(b))


def dataset_files(args) -> list[dict]:
    found={}
    for path in sorted(args.data_dir.rglob('*.pt')):
        tok={k: re.search(rf'(?:^|_){k}=(\d+)(?=_|\.|$)',path.name) for k in ('d','s0','m')}
        if not all(tok.values()): continue
        d,s0,m=(int(tok[k][1]) for k in ('d','s0','m'))
        if d not in args.dims or m not in args.seeds or s0 % d or s0//d not in args.ers: continue
        er_token=re.search(r'(?:^|_)er=(\d+)(?=_|\.|$)',path.name)
        if er_token and int(er_token[1])!=s0//d: raise ValueError('Filename ER differs from s0/d')
        key=(d,s0//d,m)
        if key in found: raise ValueError(f'Duplicate dataset {key}; narrow --data-dir')
        found[key]=dict(d=d,er=s0//d,m=m,s0=s0,path=str(path.resolve()),sha256=digest(path))
    expected={(d,e,m) for d in args.dims for e in args.ers for m in args.seeds}
    if expected != set(found): raise ValueError(f'Missing requested datasets: {sorted(expected-set(found))}')
    return [found[k] for k in sorted(found)]


def load_data(task: dict, trust_pickle: bool):
    path=Path(task['path'])
    if digest(path) != task['sha256']: raise ValueError('Dataset hash changed')
    obj=torch.load(path,map_location='cpu',weights_only=not trust_pickle)
    if not isinstance(obj,dict) or not {'X','W_true'} <= obj.keys():
        raise ValueError('Dataset must contain X and W_true; Order tensors are never used')
    x=torch.as_tensor(obj['X'],dtype=torch.float64)
    w=np.asarray(torch.as_tensor(obj['W_true']).cpu())
    d=task['d']
    if x.ndim != 2 or len(x)<2 or x.shape[1]!=d or w.shape!=(d,d): raise ValueError('Data shape mismatch')
    if not bool(torch.isfinite(x).all()) or not np.isfinite(w).all(): raise ValueError('Nonfinite data')
    truth=w!=0
    if truth.trace() or not is_dag(truth) or int(truth.sum())!=task['s0']:
        raise ValueError('Invalid ground truth or mismatching edge count')
    xt=None
    if 'X_test' in obj:
        xt=torch.as_tensor(obj['X_test'],dtype=torch.float64)
        if xt.ndim!=2 or xt.shape[1]!=d or len(xt)<1 or not bool(torch.isfinite(xt).all()):
            raise ValueError('Invalid optional X_test')
    return x,truth,xt


def summarize(out: Path, tasks: list[dict], modes: list[str], variants: list[str], experiment: str):
    rows=[]; counts={'complete':0,'missing':0,'failed':0}; init_by_task={}
    for t in tasks:
        key=f"d{t['d']}_er{t['er']}_m{t['m']}"
        for mode in modes:
            for variant in variants:
                folder=out/key/f'{mode}_{variant}'; mp=folder/'metrics.json'
                if not mp.exists(): counts['missing']+=1; continue
                r=json.loads(mp.read_text())
                if r.get('experiment_id')!=experiment: raise ValueError('Foreign results in output')
                if r['status']!='complete': counts['failed']+=1; continue
                for name,sha in r['artifacts'].items():
                    if not (folder/name).is_file() or digest(folder/name)!=sha: raise ValueError(f'Corrupt artifact {folder/name}')
                with np.load(folder/'final.npz',allow_pickle=False) as f:
                    truth=f['truth'].astype(bool)
                    # Recompute actual masked and thresholded outputs, not just stored numbers.
                    w=f['Wf']; p=f['P']; h=(p>=r['cfg_used']['gate_threshold']).astype(float)
                    np.fill_diagonal(h,0)
                    if not np.array_equal(h,f['H']) or not np.array_equal(w*h,f['A_hard']):
                        raise ValueError('Binary export inconsistent with factors')
                    a=w*h if mode=='hard' else w*p
                    effective=np.where(np.abs(a)>=r['cfg_used']['w_threshold'],a,0.)
                    for view,pred in [('gate',h),('effective',effective)]:
                        if metrics(truth,pred)!=r[view]: raise ValueError('Recomputed metrics mismatch')
                ih=init_by_task.setdefault(key,r['initial_sha256'])
                if ih!=r['initial_sha256']: raise ValueError('Paired initial states differ')
                row=dict(case=key,gate_mode=mode,variant=variant)
                for view in ('gate','effective'):
                    row.update({view+'_'+k:v for k,v in r[view].items()})
                row.update(ap_probability=r['ap_probability'],ap_mean_magnitude=r['ap_mean_magnitude'],runtime_seconds=r['runtime_seconds'])
                rows.append(row); counts['complete']+=1
    if rows:
        temp=out/'summary.csv.tmp'
        with temp.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        temp.replace(out/'summary.csv')
    json_write(out/'STATUS.json',counts)
    return counts


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--dims',nargs='+',type=int,default=[30])
    p.add_argument('--ers',nargs='+',type=int,default=[4])
    p.add_argument('--seeds',nargs='+',type=int,default=[1],help='Dataset m IDs, NOT direct training seeds')
    p.add_argument('--gate-modes',nargs='+',choices=['hard','soft'],default=['hard'])
    p.add_argument('--variants',nargs='+',choices=['no_cycle','raw','normalized'],default=['no_cycle','raw','normalized'])
    p.add_argument('--config',type=Path)
    p.add_argument('--fit-estimator',choices=['st_bernoulli','exact_bernoulli'])
    for flag in ('warm-iter','max-iter','T','mc-samples','log-every'):
        p.add_argument('--'+flag,type=int,default=None)
    for flag in ('lr','init-prob','mu-cycle','gate-threshold','w-threshold','relaxation-tau'):
        p.add_argument('--'+flag,type=float,default=None)
    p.add_argument('--device',default='cuda')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--train-seed-base',type=int,default=20260927)
    p.add_argument('--trust-pickle',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--retry-failed',action='store_true')
    args=p.parse_args(argv)
    if args.retry_failed and not args.resume: p.error('--retry-failed requires --resume')
    if args.threads<1 or not args.data_dir.is_dir(): p.error('Invalid threads/data-dir')
    for name in ('dims','ers','seeds','variants','gate_modes'):
        values=getattr(args,name)
        if len(values)!=len(set(values)): p.error(f'Duplicate {name}')
    if any(v<2 for v in args.dims) or any(v<1 for v in args.ers+args.seeds): p.error('Invalid d/ER/m')
    cfg_obj={} if args.config is None else json.loads(args.config.read_text())
    known={f.name for f in fields(NewHardGateConfig)}
    if not isinstance(cfg_obj,dict) or set(cfg_obj)-known: p.error('Config is not NewHardGateConfig')
    for f in fields(NewHardGateConfig):
        v=getattr(args,f.name,None)
        if v is not None: cfg_obj[f.name]=v
    cfg=NewHardGateConfig(**cfg_obj); cfg.validate()
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    tasks=dataset_files(args)
    # Preflight every data file before any training or output is created.
    for t in tasks:
        x,_,_=load_data(t,args.trust_pickle); t['n']=len(x)
        t['train_seed']=(args.train_seed_base+10000*t['d']+100*t['er']+t['m'])%(2**32)
    sources={str(f.relative_to(ROOT)):digest(f) for f in [ROOT/'src/new_hardgate_linear.py',
            ROOT/'src/differentiable_order_wg_newv2_debug.py',Path(__file__).resolve()]}
    plan=dict(schema=1,protocol='new_hardgate_v1',tasks=tasks,config=asdict(cfg),modes=args.gate_modes,
              variants=args.variants,device=args.device,threads=args.threads,sources=sources,
              environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__))
    experiment=canonical_hash(plan)
    print(json.dumps(dict(experiment_id=experiment,datasets=len(tasks),fits=len(tasks)*len(args.variants)*len(args.gate_modes),
                         cfg=asdict(cfg),data=[{k:t[k] for k in ('d','er','m','n','train_seed')} for t in tasks]),indent=2))
    if args.dry_run: return 0
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; request CPU explicitly')
    out=args.out_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (out/'.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        mf=out/'manifest.json'
        if mf.exists():
            if not args.resume or canonical_hash(json.loads(mf.read_text()))!=experiment:
                raise ValueError('Existing output/protocol mismatch; use a NEW --out-dir')
        else:
            if any(f.name!='.lock' for f in out.iterdir()): raise ValueError('Nonempty output without manifest')
            json_write(mf,plan)
        for t in tasks:
            x,truth,xt=load_data(t,args.trust_pickle)
            for mode in args.gate_modes:
                for variant in args.variants:
                    folder=out/f"d{t['d']}_er{t['er']}_m{t['m']}"/f'{mode}_{variant}'
                    mp=folder/'metrics.json'
                    if folder.exists():
                        previous=json.loads(mp.read_text()) if mp.exists() else {}
                        if previous.get('status')=='complete':
                            if previous.get('experiment_id')!=experiment: raise ValueError('Foreign fit')
                            for name,sha in previous['artifacts'].items():
                                if digest(folder/name)!=sha: raise ValueError('Corrupt completed artifact')
                            print('SKIP',folder.name,flush=True); continue
                        if not args.retry_failed: raise RuntimeError('Incomplete fit; use --resume --retry-failed to archive/restart')
                        archive=out/'previous_attempts'/f'{folder.parent.name}_{folder.name}_{time.time_ns()}'
                        archive.parent.mkdir(exist_ok=True); folder.rename(archive)
                    folder.mkdir(parents=True)
                    used=replace(cfg,gate_mode=mode,variant=variant,seed=t['train_seed'])
                    used.validate(); row=dict(status='running',experiment_id=experiment,cfg_used=asdict(used),dataset=t)
                    json_write(mp,row)
                    try:
                        model=NewHardGateLinear(t['d'],used,device)
                        initial=model.export(); ih=state_hash(initial)
                        npz_write(folder/'initial.npz',initial)
                        index=[]
                        def observe(meta,arrays):
                            name=f"snapshots/s{meta['stage']}_i{meta['stage_step']:07d}.npz"
                            npz_write(folder/name,arrays)
                            index.append(dict(meta,file=name,sha256=digest(folder/name)))
                            json_write(folder/'trace.json',index)
                        if device.type=='cuda': torch.cuda.synchronize(device)
                        started=time.perf_counter(); model.fit(x,observe)
                        if device.type=='cuda': torch.cuda.synchronize(device)
                        result=model.export(); result.update(truth=truth,data_mean=model.data_mean.cpu(),cov=model.cov.cpu())
                        npz_write(folder/'final.npz',result)
                        arrays={k:np.asarray(v) for k,v in result.items()}
                        row.update(status='complete',runtime_seconds=time.perf_counter()-started,initial_sha256=ih,
                            gate=metrics(truth,arrays['H']),effective=metrics(truth,arrays['A_effective']),
                            ap_probability=average_precision(truth,arrays['P']),
                            ap_mean_magnitude=average_precision(truth,np.abs(arrays['A_mean'])),
                            updates=model.records[-1]['updates'],completion_means_converged=False)
                        if xt is not None:
                            ctest=(xt-model.data_mean.cpu()).T@(xt-model.data_mean.cpu())/len(xt)
                            row['test_model_score']=float(covariance_score(ctest,result['A_model']))
                        files=['initial.npz','final.npz','trace.json']+[r['file'] for r in index]
                        row['artifacts']={name:digest(folder/name) for name in files}
                        json_write(mp,row)
                        print('DONE',folder.parent.name,folder.name,'gate',row['gate'],'effective',row['effective'],flush=True)
                    except BaseException as exc:
                        row.update(status='failed',error=repr(exc),traceback=traceback.format_exc())
                        json_write(mp,row); raise
        print('Verified:',summarize(out,tasks,args.gate_modes,args.variants,experiment))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
