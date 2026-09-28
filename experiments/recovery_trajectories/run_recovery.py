#!/usr/bin/env python3
"""Matched full recovery trajectories on EXISTING continuous-data SEM files.

No data generator, planted cycle, teacher initialization, frozen weights,
replacement fitting objective, order cues, or hidden training-budget override.
"""
from __future__ import annotations
import argparse
import contextlib
import dataclasses
import fcntl
import json
import os
from pathlib import Path
import platform
import random
import shutil
import signal
import time
import traceback
import uuid
import numpy as np
import torch
from common import (VARIANTS, CHANGES, NAMES, canonical, json_write, digest, fingerprint,
                    state_hash, npz_write, load_source, derive_config, discover, load_data, evaluate)
from record_training import train

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family',choices=NAMES,required=True)
    p.add_argument('--reference-root',type=Path,required=True,help='ONE normalized experiment with per-case metrics.json/cfg_used')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source-dir',type=Path,default=ROOT/'src')
    p.add_argument('--data-dir',type=Path,help='Explicit replacement directory for moved .pt files; same basename')
    p.add_argument('--dims',nargs='+',type=int,default=[60])
    p.add_argument('--ers',nargs='+',type=int,default=[4,8])
    p.add_argument('--mids',nargs='+',type=int,default=[1,2,3,4,5],help='Dataset replicate m; NOT the training seed')
    p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS))
    p.add_argument('--device',default='cuda')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--initialization-dtype',choices=['float32','float64'],help='Default: linear float64, nonlinear float32; training remains float64')
    p.add_argument('--trace-every',type=int,default=1000,help='Snapshot interval within each original stage; 0 saves stage boundaries only')
    p.add_argument('--require-n',type=int,default=10000,help='Check sample size without truncating; 0 disables this guard')
    p.add_argument('--trust-pickle',action='store_true',help='Only for your own trusted legacy NumPy/pickle .pt')
    p.add_argument('--dry-run',action='store_true',help='Validate ALL selected data/configs, no training or output')
    p.add_argument('--resume',action='store_true',help='Skip hash-validated successful fits, NOT optimizer-checkpoint continuation')
    p.add_argument('--retry-failed',action='store_true',help='With --resume, archive and restart interrupted fits from the original seed')
    return p


def environment(device):
    result=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                device=str(device),tf32=False)
    if device.type=='cuda':
        if not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
        result.update(cuda_version=torch.version.cuda,gpu=torch.cuda.get_device_name(device))
    return result


def folder_for(root,task,variant):
    return root / f"d{task['d']}_s0{task['s0']}_er{task['er']}_result" / f"m={task['m']}" / variant


def verify_fit(folder: Path, run_id=None):
    r=json.loads((folder/'metrics.json').read_text())
    if r.get('status')!='success': raise ValueError(f'Not successful: {folder}')
    if run_id is not None and r['run_id']!=run_id: raise ValueError('Run protocol mismatch')
    for name,sha in r['artifacts'].items():
        if not (folder/name).is_file() or digest(folder/name)!=sha: raise ValueError(f'Corrupt/missing {folder/name}')
    index=json.loads((folder/'trace_index.json').read_text())
    for row in index['snapshots']:
        if not (folder/row['file']).is_file() or digest(folder/row['file'])!=row['sha256']:
            raise ValueError(f'Corrupt snapshot: {folder/row["file"]}')
    if sum(a['status']=='success' for a in index['attempts'])!=r['cfg_used']['T']:
        raise ValueError('Incomplete outer stages')
    return r


def run_fit(args,task,variant,cfg_type,base,protocol_id,device):
    cfg,changed=derive_config(task['cfg_reference'],args.family,variant,cfg_type)
    folder=folder_for(args.out,task,variant)
    run_id=fingerprint(dict(protocol=protocol_id,task=task,variant=variant))
    old_path=folder/'metrics.json'
    if folder.exists():
        old=json.loads(old_path.read_text()) if old_path.exists() else None
        if old and old.get('run_id')!=run_id: raise ValueError(f'Foreign protocol: {folder}')
        if old and old.get('status')=='success':
            if not args.resume: raise FileExistsError(f'Use --resume for {folder}')
            verify_fit(folder,run_id); print(f'SKIP {folder}',flush=True); return
        if not (args.resume and args.retry_failed):
            raise RuntimeError(f'Incomplete result {folder}; use --resume --retry-failed to archive and restart')
        archive=args.out/'previous_attempts'/uuid.uuid4().hex
        archive.parent.mkdir(parents=True,exist_ok=True); shutil.move(str(folder),str(archive))
    folder.mkdir(parents=True,exist_ok=False)
    record=dict(status='running',run_id=run_id,protocol_id=protocol_id,
                **{k:task[k] for k in ('family','d','s0','er','m','seed','dataset_path','reference_path')},
                cfg_reference=task['cfg_reference'],cfg_used=canonical(dataclasses.asdict(cfg)),
                changed_cfg_fields=changed,dataset_sha256=task['dataset_sha256'],
                x_sha256=task['x_sha256'],truth_sha256=task['truth_sha256'])
    json_write(old_path,record)
    try:
        if digest(Path(task['reference_path']))!=task['reference_sha256']: raise RuntimeError('Reference changed after preflight')
        if digest(Path(task['dataset_path']))!=task['dataset_sha256']: raise RuntimeError('Dataset changed after preflight')
        x,b=load_data(task,args.trust_pickle);x=x.to(device)
        torch.set_default_dtype(getattr(torch,args.initialization_dtype))
        random.seed(task['seed']); np.random.seed(task['seed']); torch.manual_seed(task['seed'])
        if device.type=='cuda': torch.cuda.manual_seed_all(task['seed']); torch.cuda.synchronize()
        started=time.perf_counter()
        with (folder/'train.log').open('w') as f,contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):
            recorder,arrays=train(x,cfg,args.family,base,folder,args.trace_every)
        if device.type=='cuda': torch.cuda.synchronize()
        elapsed=time.perf_counter()-started
        # Truth enters recovery evaluation only after the original fit returns.
        metric=evaluate(arrays['A'],b,float(cfg.w_threshold))
        npz_write(folder/'truth.npz',dict(B=b));json_write(folder/'reference.json',task)
        files=['final.npz','truth.npz','trace_index.json','reference.json','train.log']
        if (folder/'training_context.npz').exists(): files.append('training_context.npz')
        record.update(status='success',metrics=metric,initial_state_sha256=recorder.initial_hash,
                      attempts=recorder.attempts,runtime_seconds_including_recording=elapsed,
                      update_proposals_success=sum(a['update_proposals'] for a in recorder.attempts if a['status']=='success'),
                      update_proposals_all=sum(a['update_proposals'] for a in recorder.attempts),
                      artifacts={name:digest(folder/name) for name in files})
        json_write(old_path,record)
        hashes=[]
        for other in args.variants:
            mp=folder_for(args.out,task,other)/'metrics.json'
            if mp.exists():
                row=json.loads(mp.read_text())
                if row.get('status')=='success': hashes.append(row['initial_state_sha256'])
        if len(set(hashes))>1: raise RuntimeError('PAIRED INITIALIZATION MISMATCH; do not interpret scores')
        print(f"DONE {args.family} d={task['d']} er={task['er']} m={task['m']} {variant}: "
              f"SHD={metric['shd']} F1={metric['f1']:.6f} snapshots={len(recorder.rows)}",flush=True)
    except BaseException as exc:
        record.update(status='interrupted' if isinstance(exc,(KeyboardInterrupt,SystemExit)) else 'failed',
                      error=repr(exc),traceback=traceback.format_exc())
        json_write(old_path,record); raise


def main(argv=None):
    args=parser().parse_args(argv)
    if args.threads<1 or args.trace_every<0 or args.require_n<0: raise ValueError('Invalid recording/sample/thread arguments')
    for key in ('dims','ers','mids'):
        seq=getattr(args,key)
        if min(seq)<1 or len(set(seq))!=len(seq): raise ValueError(f'Invalid or duplicate {key}')
    if len(set(args.variants))!=len(args.variants): raise ValueError('Duplicate variants')
    if args.retry_failed and not args.resume: raise ValueError('--retry-failed requires --resume')
    args.out=args.out.expanduser().resolve()
    args.initialization_dtype=args.initialization_dtype or ('float64' if args.family=='linear' else 'float32')
    mod,cfg_type,base=load_source(args.source_dir,args.family)
    tasks=discover(args.reference_root,args.family,args.dims,args.ers,args.mids,cfg_type,args.data_dir)
    for task in tasks:
        for path in (Path(task['dataset_path']),Path(task['reference_path']),Path(mod.__file__)):
            if args.out==path or args.out in path.parents:
                raise ValueError('Output must not contain input/reference/source files')
        if args.out==args.reference_root.resolve() or args.reference_root.resolve() in args.out.parents:
            raise ValueError('Output must be outside the reference tree')
        x,b=load_data(task,args.trust_pickle)
        if args.require_n and len(x)!=args.require_n:
            raise ValueError(f"n={len(x)} not --require-n={args.require_n}; no automatic subsampling: {task['dataset_path']}")
        task.update(n=len(x),dataset_sha256=digest(Path(task['dataset_path'])),
                    x_sha256=state_hash({'X':x}),truth_sha256=state_hash({'B':b}))
        for v in args.variants: derive_config(task['cfg_reference'],args.family,v,cfg_type)
    device=torch.device(args.device); env=environment(device) if not args.dry_run else dict(device=args.device,validated_cuda=False)
    code={p.name:digest(p) for p in (HERE/'common.py',HERE/'record_training.py',Path(__file__).resolve())}
    protocol=dict(schema=1,family=args.family,tasks=tasks,variants=args.variants,
                  source_path=str(Path(mod.__file__).resolve()),source_sha256=digest(Path(mod.__file__)),
                  code_sha256=code,initialization_dtype=args.initialization_dtype,training_dtype='float64',
                  trace_every=args.trace_every,require_n=args.require_n,threads=args.threads,
                  environment=env,interventions=CHANGES,truth_used_by_optimizer=False)
    print(f"PREFLIGHT: {len(tasks)} datasets, {len(tasks)*len(args.variants)} full fits; no budget overrides.")
    for t in tasks:
        c=t['cfg_reference']; head=c.get('cycle_head',c.get('cycle_scales'))
        print(f"{args.family} d={t['d']} er={t['er']} m={t['m']} n={t['n']} seed={t['seed']} "
              f"T={c['T']} warm={c['warm_iter']} final={c['max_iter']} lr={c['lr']} "
              f"cycle={c['mu_cycle']} head={head} head_dtype={c['head_dtype']} "
              f"lambda={c.get('lambda1',c.get('lambda_A_l1'))} threshold={c['w_threshold']}")
    if args.dry_run:
        print('DRY RUN validated every selected .pt/config; no training or output creation.'); return
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        mp=args.out/'manifest.json'
        if mp.exists():
            if not args.resume: raise FileExistsError('Existing output; use --resume')
            if json.loads(mp.read_text())!=canonical(protocol): raise ValueError('Protocol/data/source/environment changed; use a new output directory')
        elif any(p.name!='.lock' for p in args.out.iterdir()): raise ValueError('Nonempty output without manifest')
        else: json_write(mp,protocol)
        json_write(args.out/'sessions'/f'{uuid.uuid4().hex}.json',
                   dict(pid=os.getpid(),cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
                        mps_pipe=os.getenv('CUDA_MPS_PIPE_DIRECTORY'),environment=env))
        torch.set_num_threads(args.threads)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        def interrupted(signum,frame): raise KeyboardInterrupt(f'signal {signum}')
        signal.signal(signal.SIGTERM,interrupted)
        try:
            for t in tasks:
                for v in args.variants: run_fit(args,t,v,cfg_type,base,fingerprint(protocol),device)
        finally:
            states=[]
            for t in tasks:
                for v in args.variants:
                    mp=folder_for(args.out,t,v)/'metrics.json'
                    rec=json.loads(mp.read_text()) if mp.exists() else {'status':'pending'}
                    states.append(dict(d=t['d'],er=t['er'],m=t['m'],variant=v,
                                       status=rec['status'],error=rec.get('error')))
            json_write(args.out/'run_status.json',states)
        from analyze_recovery import analyze
        analyze(args.out,cycle_thresholds=(0.01,0.1,0.3))


if __name__=='__main__': main()
