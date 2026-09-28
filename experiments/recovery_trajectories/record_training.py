"""Read-only observers around ORIGINAL fit/minimize. No ground truth input.

Snapshots are for analysis, not resumable optimizer checkpoints. Stage-local
indices count update proposals; failed attempts are explicitly separated.
"""
from __future__ import annotations
import inspect
import math
from pathlib import Path
import time
import numpy as np
import torch
from common import json_write, npz_write, digest, state_hash


def cpu(a):
    return a.detach().cpu().numpy().copy()


def scalar(a):
    v = float(a)
    return v if math.isfinite(v) else None


class Recorder:
    def __init__(self, out: Path, every: int):
        self.out = Path(out); (self.out/'snapshots').mkdir(parents=True, exist_ok=True)
        self.every = every; self.rows = []; self.attempts = []; self.stage = 1
        self.active = None; self.started = time.perf_counter(); self.initial_hash = None

    def begin(self, kw: dict):
        if self.active is not None: raise RuntimeError('Nested minimize observer')
        row = dict(attempt=len(self.attempts)+1, stage=self.stage, status='running',
                   mu=float(kw['mu']), mu_cycle=float(kw['mu_cycle']), s=float(kw['s']),
                   lr_start=float(kw['lr']), max_iter=int(kw['max_iter']))
        if 'lr_decay' in kw: row['lr_decay'] = bool(kw['lr_decay'])
        self.attempts.append(row); self.active = row; self.flush()

    def snapshot(self, arrays: dict, stats: dict, local_updates: int, phase: str):
        row = dict(attempt=self.active['attempt'], stage=self.active['stage'],
                   local_updates=int(local_updates), phase=phase, elapsed_seconds=time.perf_counter()-self.started)
        name = f"snapshots/a{row['attempt']:03d}_u{local_updates:07d}_{phase}.npz"
        npz_write(self.out/name, arrays)
        row.update(stats, file=name, sha256=digest(self.out/name))
        self.rows.append(row)
        if self.initial_hash is None:
            keys = ('M','Z') if 'M' in arrays else tuple(k for k in arrays if k.startswith('state__'))
            self.initial_hash = state_hash({k: arrays[k] for k in keys})
        self.flush()

    def end(self, success: bool, updates: int, lr_end=None, error=None):
        self.active.update(status='success' if success else 'failed', update_proposals=int(updates))
        if lr_end is not None: self.active['lr_end'] = float(lr_end)
        if error: self.active['error'] = error
        if success: self.stage += 1
        self.active = None; self.flush()

    def flush(self):
        json_write(self.out/'trace_index.json', dict(schema=1, attempts=self.attempts,
                    snapshots=self.rows, initial_state_sha256=self.initial_hash))


def observed_class(base, family: str):
    if family == 'linear':
        class Linear(base):
            def _build_WGA(self, m, z, cfg):
                out = super()._build_WGA(m,z,cfg)
                if getattr(self,'_observing',False): self._last_mz = (m,z,cfg)
                return out

            def _snapshot(self, m, z, cfg, phase):
                a,w,g,_,_ = base._build_WGA(self,m,z,cfg)
                kw = self._attempt_kw
                stats = dict(fit_score=scalar(self._score_value(a)),
                    fit_scale=float(self._cov_scale_factor), l1_adjacency=scalar(a.abs().sum()),
                    barrier=scalar(self._h_value(self._barrier_struct(a,g,cfg), kw['s'])),
                    diagonal_max=scalar(a.diag().abs().max()))
                self.recorder.snapshot(dict(A=cpu(a),Wf=cpu(w),G=cpu(g),M=cpu(m),Z=cpu(z)),
                                       stats,self._update_calls//2,phase)

            def _adam_step(self,*args,**kwargs):
                if self._update_calls%2 == 0:
                    updates=self._update_calls//2
                    if updates and self.recorder.every and updates%self.recorder.every == 0:
                        self._snapshot(*self._last_mz,'pre_update')
                self._update_calls += 1
                return super()._adam_step(*args,**kwargs)

            def minimize(self,*args,**kwargs):
                kw=inspect.signature(base.minimize).bind(self,*args,**kwargs).arguments
                self._attempt_kw=kw; self._update_calls=0; self._observing=True
                self.recorder.begin(kw)
                m,z,cfg=kw['M_init'],kw['Z_init'],kw['cfg']
                self._snapshot(m,z,cfg,'start')
                if not hasattr(self,'training_context_saved'):
                    npz_write(self.recorder.out/'training_context.npz',dict(cov=cpu(self.cov),
                              covariance_scale=np.asarray(self._cov_scale_factor)))
                    self.training_context_saved=True
                try:
                    out=super().minimize(*args,**kwargs)
                    self._snapshot(out[0],out[1],cfg,'end')
                    self.recorder.end(bool(out[2]),self._update_calls//2,out[3])
                    return out
                except BaseException as exc:
                    self.recorder.end(False,self._update_calls//2,error=repr(exc)); raise
                finally: self._observing=False
        return Linear

    class Nonlinear(base):
        def _snapshot(self,phase,info=None):
            cfg=self._attempt_kw['cfg']; dec=self.decoder
            with torch.no_grad():
                magnitude=dec.fc1_to_adj_tensor(allow_self_loops=cfg.allow_self_loops)
                a=magnitude.clone(); a.fill_diagonal_(0)
                p=self._A_to_p(magnitude,cfg)
                stats=dict(fit_score=scalar(self._data_loss(dec(self._attempt_kw['X']),self._attempt_kw['X'],cfg))
                           if info is None else scalar(info['score']), fit_scale=1.0,
                           l1_fc1=scalar(dec.fc1_l1_reg()), diagonal_max=scalar(magnitude.diag().abs().max()))
                if info is not None:
                    stats['barrier']=scalar(info['hA']); stats['cycle_loss_actual']=scalar(info['cyc'])
                arrays=dict(A=cpu(a),G=cpu(p))
                arrays.update({'state__'+k:cpu(v) for k,v in dec.state_dict().items()})
            self.recorder.snapshot(arrays,stats,self._updates,phase)

        def _objective_and_info(self,*args,**kwargs):
            out=super()._objective_and_info(*args,**kwargs)
            if self._updates and self.recorder.every and self._updates%self.recorder.every == 0:
                self._snapshot('pre_update',out[1])
            self._updates += 1
            return out

        def minimize(self,*args,**kwargs):
            kw=inspect.signature(base.minimize).bind(self,*args,**kwargs).arguments
            self._attempt_kw=kw; self._updates=0
            if sum(a['stage']==self.recorder.stage for a in self.recorder.attempts)>=64:
                raise RuntimeError('64 failed attempts in this stage; refusing endless retries')
            self.recorder.begin(kw); self._snapshot('start')
            try:
                ok=super().minimize(*args,**kwargs)
                self._snapshot('end'); self.recorder.end(bool(ok),self._updates)
                return ok
            except BaseException as exc:
                self.recorder.end(False,self._updates,error=repr(exc)); raise
    return Nonlinear


def train(x: torch.Tensor, cfg, family: str, base, out: Path, every: int):
    """Only X and configuration enter optimization; no B, order, teacher or mask."""
    cls=observed_class(base,family)
    model=(cls(x.shape[1],work_device=x.device,dtype=x.dtype,verbose=cfg.verbose) if family=='linear'
           else cls(x.shape[1],device=x.device,dtype=x.dtype,verbose=cfg.verbose))
    model.recorder=Recorder(out,every)
    returned=model.fit(x,cfg)
    if sum(a['status']=='success' for a in model.recorder.attempts)!=cfg.T:
        raise RuntimeError('Original solver did not complete all outer stages')
    if family=='linear':
        arrays=dict(A=cpu(model.A_raw_est),A_thresholded=cpu(returned),M=cpu(model.M_est),
                    Z=cpu(model.Z_est),G=cpu(model.G_est),Wf=cpu(model.Wf_est))
    else:
        arrays=dict(A=cpu(model.W_mag_est),A_thresholded=cpu(returned),G=cpu(model.G_est))
        arrays.update({'state__'+k:cpu(v) for k,v in model.decoder.state_dict().items()})
    if not all(np.isfinite(a).all() for a in arrays.values()): raise FloatingPointError('Nonfinite final parameters')
    expected=np.where(np.abs(arrays['A'])>=cfg.w_threshold,arrays['A'],0.)
    np.fill_diagonal(expected,0)
    if not np.array_equal(expected,arrays['A_thresholded']): raise RuntimeError('Source threshold export mismatch')
    npz_write(out/'final.npz',arrays)
    return model.recorder, arrays
