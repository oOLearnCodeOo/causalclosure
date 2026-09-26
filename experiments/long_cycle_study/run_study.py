#!/usr/bin/env python3
"""ER recovery and planted-candidate-cycle diagnostics using the repository solvers.
No production solver edits. CPU/CUDA; paired starts; atomic, failure-aware outputs.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import dataclasses
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch
from design import (make_graph, make_data, initial_arrays, fingerprint, metrics,
                    shortest_cycle, snapshot, exact_logmatmul)


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_sources(source_dir):
    result=[]
    for name in ('differentiable_order_wg_newv2_debug','differentiable_nonlinear_newv2'):
        path=Path(source_dir)/(name+'.py')
        if not path.is_file(): raise FileNotFoundError(path)
        spec=importlib.util.spec_from_file_location('_long_cycle_'+name,path)
        mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod
        spec.loader.exec_module(mod); result.append(mod)
    return result


def config_for(args, family, modules, variant):
    lin,nl=modules; controlled=args.mode=='controlled'
    common=dict(T=1 if controlled else args.stages, warm_iter=args.steps,
                max_iter=args.steps, lr=args.lr, checkpoint=args.log_every, tol=0.,
                mu_init=args.mu if controlled else (10. if family=='linear' else 0.3),
                mu_factor=0.1, mu_cycle=args.mu_cycle if variant=='smnc' else 0.,
                mu_cycle_factor=1. if controlled else 0.1, cycle_every=1,
                smnc_gamma=1., smnc_tau=0.1, smnc_scale_tau=0.1,
                head_dtype=args.head_dtype, w_threshold=args.threshold, verbose=False)
    if family=='linear':
        return lin.DagmaWGNewV2Config(**common, mu_rel=0., lambda1=args.lambda1,
                 s=1. if controlled else (1.,0.9,0.8,0.7,0.6),
                 cycle_head='smnc_final', smnc_matmul_backend='stable_gemm')
    return nl.DagmaNonlinearNewV2Config(**common, mu_order=0., hidden=args.hidden,
             lambda_A_l1=args.nl_lambda1, lambda_dec_l2=0.005,
             s=1., cycle_scales=(int(math.ceil(math.log2(args.d))),),
             allow_self_loops=not controlled)


def tensor(a,device):
    return torch.as_tensor(a,dtype=torch.float64,device=device)


def build_solver(modules, family, args, b, qs, paths):
    lin,nl=modules
    def emit(solver,a,step):
        record=snapshot(b,a,qs,paths,step,args.threshold,args.cycle_threshold)
        with torch.no_grad():
            if family=='linear':
                record['fit_value']=float(solver._score_value(tensor(a,args.device)).cpu())
            else:
                record['fit_value']=float(solver._data_loss(solver.decoder(solver.trace_x),solver.trace_x,solver.current_cfg).cpu())
        solver.active_trace.append(record)

    class Linear(lin.DagmaTorchLinearWGNewV2):
        def _build_WGA(self,m,z,cfg):
            self.last_mz=(m,z,cfg)
            return super()._build_WGA(m,z,cfg)
        def _adam_step(self,*a,**kw):
            # Source uses this twice per accepted proposal: M, then Z. Observe
            # the PRE-update state without splitting minimize/resetting Adam.
            if self.calls%2==0 and (self.calls//2)%args.log_every==0:
                m,z,cfg=self.last_mz
                adj=lin.DagmaTorchLinearWGNewV2._build_WGA(self,m,z,cfg)[0]
                emit(self,adj.detach().cpu().numpy(),self.calls//2)
            self.calls+=1
            return super()._adam_step(*a,**kw)
        def _soft_maxplus_matmul(self,x,y,tau,**kw):
            if args.head=='reference': return exact_logmatmul(x,y,tau)
            return super()._soft_maxplus_matmul(x,y,tau,**kw)
        def minimize(self,*a,**kw):
            self.calls=0; self.active_trace=[]
            out=super().minimize(*a,**kw)
            m,z,ok,_=out
            adj=lin.DagmaTorchLinearWGNewV2._build_WGA(self,m,z,kw['cfg'])[0]
            emit(self,adj.detach().cpu().numpy(),self.calls//2)
            self.attempts.append(dict(success=bool(ok),steps=self.calls//2,trace=self.active_trace))
            return out

    class Nonlinear(nl.DagmaTorchNonlinearWGNewV2):
        def _objective_and_info(self,*a,**kw):
            out=super()._objective_and_info(*a,**kw)
            if self.calls%args.log_every==0:
                with torch.no_grad():
                    adj=self.decoder.fc1_to_adj_tensor().detach().cpu().numpy().copy()
                    np.fill_diagonal(adj,0)
                emit(self,adj,self.calls)
            self.calls+=1
            return out
        def _soft_maxplus_matmul(self,x,y,tau):
            if args.head=='reference': return exact_logmatmul(x,y,tau)
            return super()._soft_maxplus_matmul(x,y,tau)
        def minimize(self,*a,**kw):
            self.calls=0; self.active_trace=[]
            self.trace_x=a[0] if a else kw['X']
            self.current_cfg=a[1] if len(a)>1 else kw['cfg']
            ok=super().minimize(*a,**kw)
            with torch.no_grad():
                adj=self.decoder.fc1_to_adj_tensor().detach().cpu().numpy().copy()
                np.fill_diagonal(adj,0)
            emit(self,adj,self.calls)
            self.attempts.append(dict(success=bool(ok),steps=self.calls,trace=self.active_trace))
            return ok

    solver=(Linear(args.d,torch.device(args.device),verbose=False) if family=='linear'
            else Nonlinear(args.d,torch.device(args.device),verbose=False))
    solver.attempts=[]
    return solver


def load_teacher(solver,cfg,initial,args):
    solver._init_decoder(cfg)
    dec=solver.decoder
    with torch.no_grad():
        dec.fc1.weight.copy_(tensor(initial['w1'].reshape(args.d*args.hidden,args.d),args.device))
        dec.fc1.bias.copy_(tensor(initial['bias'].reshape(-1),args.device))
        dec.fc2[0].weight.copy_(tensor(initial['w2'][:,:,None],args.device))
        dec.fc2[0].bias.copy_(tensor(initial['bias2'][:,None],args.device))
        # Only diagonals forbidden. No oracle parent/ordering mask in training.
        dec.set_fc1_pair_mask(1-solver.I if hasattr(solver,'I') else solver.mask_offdiag)


def cycle_gradients(solver, cfg, initial, qs, x, family, args):
    """Initial directional diagnostics, not an inference from final SHD.

    Linear derivative is wrt Z_q at fixed M. Nonlinear derivative is radial wrt
    the q first-layer group at fixed group direction. Do not compare their units.
    """
    if family=='linear':
        m=tensor(initial['M'],args.device); z=tensor(initial['Z'],args.device).requires_grad_()
        g=torch.sigmoid(z)*(1-solver.I); a=cfg.w_bound*torch.tanh(m)*g
        fit=cfg.mu_init*(0.5*torch.trace((solver.I-a).T@solver.cov@(solver.I-a))
                         +cfg.lambda1*a.abs().sum())
        barrier=-torch.linalg.slogdet(solver.I-a*a)[1]
        _,_,cyc=solver._compute_head_and_losses_from_Z(z,cfg)
        out=[]
        for name,loss in [('fit',fit),('barrier',barrier),('cycle',args.mu_cycle*cyc)]:
            grad=torch.autograd.grad(loss,z,retain_graph=True)[0]
            out.append((name,[float(grad[q].detach().cpu()) for q in qs]))
    else:
        dec=solver.decoder; w=dec.fc1.weight
        fit=cfg.mu_init*(solver._data_loss(dec(x),x,cfg)+cfg.lambda_A_l1*dec.fc1_l1_reg())
        barrier=dec.h_func(1.,allow_self_loops=False)
        p=solver._A_to_p(dec.fc1_to_adj_tensor(allow_self_loops=False),cfg)
        cyc=solver._compute_head_terms_from_p(p,cfg,need_order=False,need_cycle=True)[3]
        out=[]
        for name,loss in [('fit',fit),('barrier',barrier),('cycle',args.mu_cycle*cyc)]:
            grad=torch.autograd.grad(loss,w,retain_graph=True)[0].view(args.d,args.hidden,args.d)
            vals=[]
            for i,j in qs:
                direction=w.detach().view(args.d,args.hidden,args.d)[j,:,i]
                direction=direction/torch.linalg.vector_norm(direction)
                vals.append(float((grad[j,:,i]*direction).sum().detach().cpu()))
            out.append((name,vals))
    result=dict(out)
    if not all(np.isfinite(v).all() for v in result.values()): raise ValueError('Non-finite initial gradient')
    return result


def run_one(modules,args,family,b,qs,paths,x,initial,variant,seed,dest):
    cfg=config_for(args,family,modules,variant)
    torch.manual_seed(seed+100000); np.random.seed(seed+100000)
    if args.device.startswith('cuda'): torch.cuda.manual_seed_all(seed+100000)
    torch.set_default_dtype(getattr(torch,args.initialization_dtype))
    solver=build_solver(modules,family,args,b,qs,paths)
    xt=tensor(x,args.device); start=time.monotonic(); init_hash=None
    gradients=None
    if args.mode=='controlled':
        if family=='linear':
            xc=xt-xt.mean(0); solver.cov=xc.T@xc/len(xc)
            m=tensor(initial['M'],args.device); z=tensor(initial['Z'],args.device)
            init_hash=fingerprint(m,z)
            np.savez_compressed(dest/'initial_state.npz',M=m.cpu().numpy(),Z=z.cpu().numpy())
            gradients=cycle_gradients(solver,cfg,initial,qs,xt,family,args)
            m,z,ok,_=solver.minimize(m,z,mu=cfg.mu_init,mu_rel=0.,mu_cycle=cfg.mu_cycle,
                                  s=1.,max_iter=args.steps,lr=cfg.lr,cfg=cfg)
            a=solver._build_WGA(m,z,cfg)[0].detach().cpu().numpy()
            state=dict(M=m.cpu().numpy(),Z=z.cpu().numpy())
        else:
            load_teacher(solver,cfg,initial,args)
            init_hash=fingerprint(*solver.decoder.state_dict().values())
            np.savez_compressed(dest/'initial_state.npz',**{k:v.detach().cpu().numpy() for k,v in solver.decoder.state_dict().items()})
            gradients=cycle_gradients(solver,cfg,initial,qs,xt,family,args)
            ok=solver.minimize(xt,cfg,mu=cfg.mu_init,mu_order=0.,mu_cycle=cfg.mu_cycle,
                              s=1.,max_iter=args.steps,lr=cfg.lr,lr_decay=False)
            a=solver.decoder.fc1_to_adj_tensor().detach().cpu().numpy().copy(); np.fill_diagonal(a,0)
            state={k:v.detach().cpu().numpy() for k,v in solver.decoder.state_dict().items()}
        if not ok: raise RuntimeError('Controlled-stage solver returned failure; not a completed fit')
    else:
        # Observe the actual initial state, then recreate it with the same seed
        # in fit. The test suite checks observer vs unobserved solver parity.
        if family=='linear':
            z=torch.full((args.d,args.d),cfg.z_init_offdiag,dtype=torch.float64,device=args.device)
            m=torch.zeros_like(z); solver._enforce_diag_(m,z,cfg)
            init_hash=fingerprint(m,z)
            np.savez_compressed(dest/'initial_state.npz',M=m.cpu().numpy(),Z=z.cpu().numpy())
        else:
            solver._init_decoder(cfg); init_hash=fingerprint(*solver.decoder.state_dict().values())
            np.savez_compressed(dest/'initial_state.npz',**{k:v.detach().cpu().numpy() for k,v in solver.decoder.state_dict().items()})
        torch.manual_seed(seed+100000)
        if args.device.startswith('cuda'): torch.cuda.manual_seed_all(seed+100000)
        solver.fit(xt,cfg)
        if sum(t['success'] for t in solver.attempts)!=cfg.T:
            raise RuntimeError('Not all outer stages completed successfully')
        if family=='linear':
            a=solver.A_raw_est.detach().cpu().numpy()
            state=dict(M=solver.M_est.cpu().numpy(),Z=solver.Z_est.cpu().numpy())
        else:
            a=solver.W_mag_est.detach().cpu().numpy()
            state={k:v.detach().cpu().numpy() for k,v in solver.decoder.state_dict().items()}
    if not np.isfinite(a).all(): raise ValueError('Non-finite final adjacency')
    np.savez_compressed(dest/'final.npz',A=a,B=b,**state)
    write_json(dest/'trace.json',solver.attempts)
    # Assess actual s=1 domain for controlled starts and ends; do not conflate
    # numerical optimizer return status with recovery quality/convergence.
    radius=float(np.max(np.abs(np.linalg.eigvals(a*a))))
    if args.mode=='controlled' and radius>=1.:
        raise RuntimeError('Final point outside controlled log-det domain')
    q_last=[float(abs(a[q])) for q in qs]
    row=dict(status='complete',family=family,variant=variant,head=args.head,d=args.d,
             true_edges=int(b.sum()),edge_ratio=float(b.sum()/args.d),n=len(x),seed=seed,
             data_sha=fingerprint(x,b),init_sha=init_hash,config=dataclasses.asdict(cfg),
             actual_steps=sum(t['steps'] for t in solver.attempts if t['success']),
             failed_attempts=sum(not t['success'] for t in solver.attempts),
             elapsed_seconds=time.monotonic()-start,metrics=metrics(b,a,args.threshold),
             q_final=q_last,initial_gradients=gradients,spectral_radius_squared_adjacency=radius,
             final_sha=sha_file(dest/'final.npz'),trace_sha=sha_file(dest/'trace.json'))
    if qs:
        tr=solver.attempts[-1]['trace']
        row['path_retention']=tr[-1]['path_retention']
        row['q_first_below_10pct']=[next((t['step'] for t in tr if t['q_values'][i]<=args.q_current*.1),None) for i in range(len(qs))]
        row['shorter_cycle_seen']=[any(t['q_min_cycle'][i] is not None and t['q_min_cycle'][i]<args.length_current for t in tr) for i in range(len(qs))]
    write_json(dest/'result.json',row)
    return row


def cases(args):
    for family in args.families:
        for seed in args.seeds:
            if args.mode=='er': yield family,seed,'er',0,0.
            else:
                for motif in args.motifs:
                    for length in args.lengths:
                        for q in args.q_strengths: yield family,seed,motif,length,q


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir',type=Path,default=Path(__file__).resolve().parents[2]/'src')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--mode',choices=['controlled','er'],default='controlled')
    parser.add_argument('--families',nargs='+',choices=['linear','nonlinear'],default=['linear','nonlinear'])
    parser.add_argument('--d',type=int,default=32)
    parser.add_argument('--lengths',type=int,nargs='+',default=[4,8,16])
    parser.add_argument('--motifs',nargs='+',choices=['single','overlap','disjoint'],default=['single'])
    parser.add_argument('--q-strengths',type=float,nargs='+',default=[0.4])
    parser.add_argument('--seeds',type=int,nargs='+',default=[1,2,3])
    parser.add_argument('--er',type=int,default=2)
    parser.add_argument('--n',type=int,default=2000)
    parser.add_argument('--steps',type=int,default=1500,help='Controlled: total. ER: steps per outer stage.')
    parser.add_argument('--stages',type=int,default=5)
    parser.add_argument('--hidden',type=int,default=10)
    parser.add_argument('--lr',type=float,default=3e-4)
    parser.add_argument('--mu',type=float,default=0.1,help='Controlled single-stage data coefficient')
    parser.add_argument('--mu-cycle',type=float,default=0.1)
    parser.add_argument('--lambda1',type=float,default=0.03)
    parser.add_argument('--nl-lambda1',type=float,default=1e-4)
    parser.add_argument('--threshold',type=float,default=0.3)
    parser.add_argument('--cycle-threshold',type=float,default=0.01)
    parser.add_argument('--log-every',type=int,default=100)
    parser.add_argument('--head',choices=['source','reference'],default='source')
    parser.add_argument('--head-dtype',choices=['float32','float64'],default='float64')
    parser.add_argument('--initialization-dtype',choices=['float32','float64'],default='float32')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args(argv)
    if min(args.d,args.n,args.steps,args.stages,args.hidden,args.log_every,args.threads)<1: parser.error('Positive integer arguments required')
    for name in ('lr','mu','mu_cycle','threshold','cycle_threshold'):
        if not math.isfinite(getattr(args,name)) or getattr(args,name)<=0: parser.error(f'Invalid {name}')
    if args.threshold>=0.7: parser.error('threshold must be below true group/edge strength 0.7')
    if not all(math.isfinite(q) and args.cycle_threshold<q<1 for q in args.q_strengths): parser.error('q must exceed cycle-threshold and be <1')
    if args.head=='reference' and args.d>96: parser.error('Reference logsumexp is for small d<=96')
    all_cases=list(cases(args))
    if len(all_cases)!=len(set(all_cases)): parser.error('Duplicate case arguments')
    for f,s,m,l,q in all_cases: make_graph(args.d,l,m,s,args.er)
    modules=load_sources(args.source_dir)
    for f in args.families: config_for(args,f,modules,'smnc')
    if args.dry_run:
        print(json.dumps(dict(d=args.d,mode=args.mode,cases=len(all_cases),fits=2*len(all_cases),head=args.head))); return 0
    if args.device.startswith('cuda') and not torch.cuda.is_available(): parser.error('CUDA requested but unavailable; no CPU fallback')
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    protocol={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ('out','resume','dry_run')}
    protocol['source_sha']={p.name:sha_file(p) for p in args.source_dir.glob('differentiable*newv2*.py')}
    protocol['driver_sha']={name:sha_file(Path(__file__).parent/name) for name in ('design.py','run_study.py')}
    protocol['environment']=dict(torch=torch.__version__,numpy=np.__version__,python=sys.version)
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=args.out/'manifest.json'
        if manifest.exists():
            if not args.resume: raise RuntimeError('Existing output: use --resume or a fresh --out')
            if json.loads(manifest.read_text())!=protocol: raise RuntimeError('Protocol/source/environment changed; use a fresh output directory')
        else: write_json(manifest,protocol)
        rows=[]; failures=[]
        for family,seed,motif,length,q in all_cases:
            args.length_current=length; args.q_current=q
            name=f'{family}_{motif}_d{args.d}_L{length}_q{q:g}_s{seed}'
            folder=args.out/name; folder.mkdir(exist_ok=True)
            b,qs,paths=make_graph(args.d,length,motif,seed,args.er)
            x,xt,teacher=make_data(b,family,args.n,seed,args.hidden)
            a0,initial=initial_arrays(b,qs,teacher,family,q)
            if qs and any(shortest_cycle(a0,e,args.cycle_threshold)!=length for e in qs):
                raise RuntimeError('Planted q has wrong shortest-cycle length')
            initial_hash=fingerprint(a0,*initial.values())
            np.savez_compressed(folder/'data.npz',X=x,X_test=xt,B=b)
            np.savez_compressed(folder/('candidate_construction.npz' if args.mode=='controlled' else 'teacher_for_data_only.npz'),A=a0,**initial)
            write_json(folder/'case.json',dict(qs=qs,paths=paths,length=length,motif=motif,
                       initialization_uses_truth=args.mode=='controlled',training_parent_mask=False,controlled_background_gate=1e-6 if args.mode=='controlled' and family=='linear' else None,
                       initialized_hash=initial_hash,initial_q_shortest=[shortest_cycle(a0,e,args.cycle_threshold) for e in qs]))
            for variant in ('backbone','smnc'):
                dest=folder/variant; dest.mkdir(exist_ok=True); rp=dest/'result.json'
                if rp.exists() and args.resume:
                    row=json.loads(rp.read_text())
                    with np.load(dest/'final.npz',allow_pickle=False) as saved:
                        correct=metrics(saved['B'],saved['A'],args.threshold)
                    if row.get('status')!='complete' or row['data_sha']!=fingerprint(x,b) or row['metrics']!=correct or row['final_sha']!=sha_file(dest/'final.npz') or row['trace_sha']!=sha_file(dest/'trace.json'):
                        raise RuntimeError('Corrupt or mismatched completed result: '+str(dest))
                else:
                    try:
                        with (dest/'train.log').open('w') as stream,contextlib.redirect_stdout(stream):
                            row=run_one(modules,args,family,b,qs,paths,x,initial,variant,seed,dest)
                        if (dest/'failure.json').exists(): (dest/'failure.json').unlink()
                    except Exception as exc:
                        failure=dict(case=name,variant=variant,error=str(exc),traceback=traceback.format_exc())
                        write_json(dest/'failure.json',failure); failures.append(failure)
                        print(name,variant,'FAILED:',exc,flush=True); continue
                rows.append(dict(case=name,**row)); print(name,variant,row['metrics'],flush=True)
        pairs=[]
        grouped={}
        for row in rows: grouped.setdefault(row['case'],{})[row['variant']]=row
        for name,pair in grouped.items():
            if set(pair)!= {'backbone','smnc'}: continue
            a,c=pair['backbone'],pair['smnc']
            if a['init_sha']!=c['init_sha'] or a['data_sha']!=c['data_sha']: raise RuntimeError('Pair initialization/data mismatch')
            ca=dict(a['config']); cc=dict(c['config']); ca.pop('mu_cycle'); cc.pop('mu_cycle')
            if ca!=cc: raise RuntimeError('More than mu_cycle changed within a pair')
            pairs.append(dict(case=name,head=args.head,base_shd=a['metrics']['shd'],smnc_shd=c['metrics']['shd'],
                base_f1=a['metrics']['f1'],smnc_f1=c['metrics']['f1'],base_ap=a['metrics']['ap'],smnc_ap=c['metrics']['ap'],
                base_q=a['q_final'],smnc_q=c['q_final'],base_path=a.get('path_retention'),smnc_path=c.get('path_retention'),
                base_q_hit=a.get('q_first_below_10pct'),smnc_q_hit=c.get('q_first_below_10pct'),
                base_shorter=a.get('shorter_cycle_seen'),smnc_shorter=c.get('shorter_cycle_seen')))
        if pairs:
            with (args.out/'paired.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(pairs[0]));writer.writeheader();writer.writerows(pairs)
        write_json(args.out/'status.json',dict(expected_fits=2*len(all_cases),completed_fits=len(rows),paired=len(pairs),failures=failures))
        print(json.dumps(dict(completed_fits=len(rows),paired=len(pairs),failed=len(failures))))
        return 1 if failures else 0

if __name__=='__main__':
    raise SystemExit(main())
