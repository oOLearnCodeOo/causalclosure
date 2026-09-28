"""Offline prediction -> edge score -> exported graph diagnostics.

These are evaluation functions, never training objectives. All adjacency arrays
use [source,target]. Models are restored copies of actual saved parameters.
"""
from __future__ import annotations
import contextlib
import copy
import math
import numpy as np
import torch
from common import evaluate, is_dag, state_hash, derive_config


def average_precision(y, scores):
    y=np.asarray(y,bool).ravel();scores=np.asarray(scores,float).ravel()
    if y.size!=scores.size or not np.isfinite(scores).all():raise ValueError('Invalid AP inputs')
    if not y.size or not y.any():return 0.
    order=np.argsort(-scores,kind='stable');y,scores=y[order],scores[order]
    ends=np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),len(scores)-1]
    tp=np.cumsum(y)[ends];recall=tp/y.sum()
    return float(np.sum(np.diff(np.r_[0.,recall])*tp/(ends+1)))


def structure_metrics(a,truth):
    a=np.abs(np.array(a,float,copy=True));b=np.asarray(truth,bool)
    if a.ndim!=2 or a.shape!=b.shape or a.shape[0]!=a.shape[1] or not np.isfinite(a).all():
        raise ValueError('Invalid score matrix')
    np.fill_diagonal(a,0.)
    upper=np.triu(np.ones_like(b),1).astype(bool);off=~np.eye(len(a),dtype=bool)
    forward,reverse=a[b],a.T[b];den=forward+reverse
    margin=np.divide(forward-reverse,den,out=np.zeros_like(den),where=den>0)
    return dict(directed_ap=average_precision(b[off],a[off]),
        skeleton_ap=average_precision((b|b.T)[upper],np.maximum(a,a.T)[upper]),
        direction_margin_mean=float(margin.mean()) if len(margin) else None,
        direction_correct_fraction=float(np.mean(forward>reverse)) if len(den) else None,
        direction_tie_fraction=float(np.mean(forward==reverse)) if len(den) else None,
        direction_zero_evidence_fraction=float(np.mean(den==0)) if len(den) else None)


def export_masks(a,threshold,edge_ratios=(2.,4.,8.),oracle_k=None):
    """No DAG projection. Do not invent zero-score edges to fill a budget."""
    scores=np.abs(np.array(a,float,copy=True));np.fill_diagonal(scores,0.)
    if threshold<0 or not math.isfinite(threshold) or not np.isfinite(scores).all():
        raise ValueError('Invalid export inputs')
    yield 'threshold',float(threshold),None,(scores>=threshold)&(scores>0),False
    requests=[]
    for ratio in edge_ratios:
        if ratio<=0 or not math.isfinite(ratio):raise ValueError('Invalid edge ratio')
        requests.append(('fixed_budget',float(ratio),int(round(ratio*len(a)))))
    if oracle_k is not None:requests.append(('oracle_budget',None,int(oracle_k)))
    ids=np.flatnonzero(scores.ravel()>0);ids=ids[np.argsort(-scores.ravel()[ids],kind='stable')]
    for mode,ratio,k in requests:
        if k<0:raise ValueError('Invalid edge budget')
        mask=np.zeros_like(scores,bool);mask.ravel()[ids[:k]]=True
        tied=bool(0<k<len(ids) and scores.ravel()[ids[k-1]]==scores.ravel()[ids[k]])
        yield mode,ratio,k,mask,tied


@contextlib.contextmanager
def preserved_rng(device='cpu',initialization_dtype='float64'):
    dev=torch.device(device)
    devices=[torch.cuda.current_device() if dev.index is None else dev.index] if dev.type=='cuda' else []
    dtype=torch.get_default_dtype()
    with torch.random.fork_rng(devices=devices):
        try:
            torch.set_default_dtype(getattr(torch,initialization_dtype));yield
        finally:torch.set_default_dtype(dtype)


def restore_model(base,cfg,family,arrays,device='cpu',context=None,initialization_dtype='float64'):
    """Restore actual W/G/decoder state, never arbitrarily infer G from A."""
    dev=torch.device(device);d=len(arrays['A'])
    with preserved_rng(dev,initialization_dtype):
        if family=='linear':
            model=base(d,work_device=dev,dtype=torch.float64,verbose=False)
            if context is not None:
                model.cov=torch.as_tensor(context['cov'],dtype=torch.float64,device=dev)
                model._cov_scale_factor=float(np.asarray(context['covariance_scale']))
            m=torch.as_tensor(arrays['M'],dtype=torch.float64,device=dev)
            z=torch.as_tensor(arrays['Z'],dtype=torch.float64,device=dev)
            a=model._build_WGA(m,z,cfg)[0]
        else:
            model=base(d,device=dev,dtype=torch.float64,verbose=False);model._init_decoder(cfg)
            state={k[len('state__'):]:torch.as_tensor(v,device=dev) for k,v in arrays.items() if k.startswith('state__')}
            model.decoder.load_state_dict(state,strict=True);model.decoder.eval()
            a=model.decoder.fc1_to_adj_tensor(allow_self_loops=cfg.allow_self_loops).detach().clone()
            a.fill_diagonal_(0.)
    if not np.allclose(a.detach().cpu().numpy(),arrays['A'],rtol=1e-10,atol=1e-11):
        raise ValueError('Saved parameter reconstruction mismatch')
    return model


def predict(model,arrays,family,x,support=None,batch_size=256):
    if family=='linear':
        a=torch.as_tensor(arrays['A'],dtype=x.dtype,device=x.device)
        if support is not None:a=a*torch.as_tensor(support,dtype=x.dtype,device=x.device)
        with torch.no_grad():return x@a
    decoder=model.decoder if support is None else copy.deepcopy(model.decoder)
    if support is not None:
        mask=torch.as_tensor(support,dtype=x.dtype,device=x.device)
        decoder.set_fc1_pair_mask(decoder.fc1_pair_mask*mask)
    with torch.no_grad():return torch.cat([decoder(part) for part in x.split(batch_size)],dim=0)


def fit_score(y,x,family,cfg,scale=1.):
    """Original unweighted fitting score, evaluated on this sample, not objective."""
    mse=((y-x)**2).mean()
    if family=='linear':value=.5*x.shape[1]*mse/scale
    elif cfg.data_loss=='mse':value=mse
    else:value=.5*x.shape[1]*torch.log(x.shape[1]*mse)
    v=float(value.detach().cpu());return v if math.isfinite(v) else None


def difference(a,b):return a-b if a is not None and b is not None else None


def prediction_diagnostics(model,cfg,family,arrays,x,truth,edge_ratios=(2.,4.,8.),
                           oracle_topk=False,batch_size=256,thresholds=()):
    before_hash=state_hash(arrays)
    full=predict(model,arrays,family,x,batch_size=batch_size)
    no_self=np.ones_like(arrays['A'],bool);np.fill_diagonal(no_self,False)
    off=predict(model,arrays,family,x,no_self,batch_size)
    scale=model._cov_scale_factor if family=='linear' else 1.
    full_score=fit_score(full,x,family,cfg,scale);off_score=fit_score(off,x,family,cfg,scale)
    baseline=dict(continuous_mse=float(((full-x)**2).mean().cpu()),continuous_fit_score=full_score,
        no_self_mse=float(((off-x)**2).mean().cpu()),
        self_removal_prediction_mse=float(((full-off)**2).mean().cpu()),
        self_removal_fit_delta=difference(off_score,full_score))
    rows=[];masks={}
    selections=list(export_masks(arrays['A'],cfg.w_threshold,edge_ratios,
                                 int(np.asarray(truth).sum()) if oracle_topk else None))
    for th in thresholds:
        if float(th)!=float(cfg.w_threshold):selections+=list(export_masks(arrays['A'],float(th),()))
    for idx,(mode,value,k,mask,tied) in enumerate(selections):
        masked=predict(model,arrays,family,x,mask,batch_size);score=fit_score(masked,x,family,cfg,scale)
        met=evaluate(np.where(mask,arrays['A'],0.),truth,0.)
        rows.append(dict(export_mode=mode,export_value=value,requested_edges=k,selected_edges=int(mask.sum()),
            cutoff_tied=tied,is_dag=is_dag(mask),extraction_mse=float(((full-masked)**2).mean().cpu()),
            offdiag_extraction_mse=float(((off-masked)**2).mean().cpu()),
            exported_mse=float(((masked-x)**2).mean().cpu()),exported_fit_score=score,
            fit_delta=difference(score,full_score),**baseline,
            **{'graph_'+key:met[key] for key in ('shd','f1','tp','fp','fn','predicted_edges','reversed_fp')}))
        masks[f'mask_{idx}']=mask
    if state_hash(arrays)!=before_hash:raise RuntimeError('Diagnostics mutated saved arrays')
    return rows,masks


def jacobian_rms(model,x,family,arrays,batch_size=64):
    """Local functional dependence, NOT a total causal or intervention effect.

    The original decoder is row-independent. Summing one output column gives
    each sample's partials without cross-sample terms.
    """
    if family=='linear':return np.abs(arrays['A']).copy()
    d=x.shape[1];squares=torch.zeros((d,d),dtype=x.dtype,device=x.device)
    with torch.enable_grad():
        for part in x.split(batch_size):
            xx=part.detach().clone().requires_grad_(True);out=model.decoder(xx)
            for j in range(d):
                grad=torch.autograd.grad(out[:,j].sum(),xx,retain_graph=j<d-1,create_graph=False)[0]
                squares[:,j]+=(grad.detach()**2).sum(0)
    return torch.sqrt(squares/len(x)).cpu().numpy()


def boundary_one_step(base,cfg_type,reference,family,arrays,attempt,x_train,context,variant,
                      device='cpu',initialization_dtype='float64'):
    """One original minimize proposal at an OUTER-STAGE START on a copy.

    Native minimize resets Adam at these boundaries. This is not a replay of
    unavailable mid-stage optimizer momentum. No truth labels enter this call.
    """
    cfg,changed=derive_config(reference,family,variant,cfg_type)
    model=restore_model(base,cfg,family,arrays,device,context,initialization_dtype)
    stage=int(attempt['stage']);dev=torch.device(device)
    cyc=0. if variant=='decomp' else float(reference['mu_cycle'])*float(reference['mu_cycle_factor'])**(stage-1)
    kw=dict(mu=float(attempt['mu']),mu_cycle=cyc,s=float(attempt['s']),max_iter=1,lr=float(attempt['lr_start']))
    with preserved_rng(dev,initialization_dtype):
        if family=='linear':
            m=torch.as_tensor(arrays['M'],dtype=torch.float64,device=dev)
            z=torch.as_tensor(arrays['Z'],dtype=torch.float64,device=dev)
            m,z,ok,lr=model.minimize(m,z,mu_rel=0.,cfg=cfg,**kw)
            a,w,g,_,_=model._build_WGA(m,z,cfg)
            after={k:v.detach().cpu().numpy().copy() for k,v in dict(A=a,Wf=w,G=g,M=m,Z=z).items()}
        else:
            ok=model.minimize(x_train.to(dev),cfg,mu_order=0.,lr_decay=bool(attempt.get('lr_decay',False)),**kw)
            a=model.decoder.fc1_to_adj_tensor(allow_self_loops=cfg.allow_self_loops).detach().clone();a.fill_diagonal_(0.)
            after=dict(A=a.cpu().numpy(),G=model._A_to_p(a,cfg).detach().cpu().numpy())
            after.update({'state__'+k:v.detach().cpu().numpy().copy() for k,v in model.decoder.state_dict().items()})
    if not ok:raise RuntimeError('Original first proposal failed its domain check')
    if not all(np.isfinite(v).all() for v in after.values()):raise ValueError('Nonfinite one-step result')
    meta=dict(variant=variant,stage=stage,mu=kw['mu'],mu_cycle=cyc,s=kw['s'],lr=kw['lr'],
        cycle_applied=(variant!='decomp' and int(cfg.cycle_every)==1),changed_cfg_fields=changed,
        kind='outer_stage_first_proposal_fresh_adam_native')
    return model,cfg,after,meta
