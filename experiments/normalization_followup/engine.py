"""Follow-up engine: original optimizer, explicit common checkpoints and diagnostics."""
from __future__ import annotations
import os,sys,json,hashlib,math,time,traceback
from pathlib import Path
from dataclasses import replace,asdict
sys.dont_write_bytecode=True
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[2]
if ROOT!=Path('/scratch/sfeng51/SMNC_proj/CausalClosure').resolve():raise RuntimeError('Wrong project root')
sys.path.insert(0,str(ROOT/'experiments/normalization_continuous'))
from run_study import dataset,metrics,is_dag,AblationConfig,LinearAblationSolver,cycle_loss
import numpy as np
import torch

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def csv_write(p,rows):
    import csv
    if not rows:return
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def read(p):return json.loads(Path(p).read_text())
def l2(g):
    x=g.double();scale=float(x.abs().max())
    return float((x/scale).norm())*scale if scale else 0.
def threshold(r,t):return next(v for v in r['thresholds'] if abs(float(v['threshold'])-float(t))<1e-10)

def make_data(case,seed,samples):
    if case['experiment']=='warmup':
        d=dataset(case['family'],seed,case['strength'],samples=samples,nodes=8)
        d.update(mask=~np.eye(8,dtype=bool),block=np.full(8,-1),back=np.zeros((8,8),dtype=bool))
        return d
    rng=np.random.default_rng(np.random.SeedSequence([seed,701]));n=28
    w=np.zeros((n,n));mask=np.zeros_like(w,dtype=bool);back=mask.copy();block=np.empty(n,int)
    start=0
    for k,length in enumerate((4,8,16)):
        block[start:start+length]=k
        for j in range(start,start+length-1):
            w[j,j+1]=case['strength']*rng.choice([-1.,1.]);mask[j,j+1]=True
        if case['family']=='mixed' or length==16:mask[start+length-1,start]=back[start+length-1,start]=True
        start+=length
    eps=rng.normal(size=(samples,n));x=eps.copy()
    for j in range(n):x[:,j]+=x[:,:j]@w[:j,j]
    perm=rng.permutation(n);ix=np.ix_(perm,perm)
    d=dict(x=x[:,perm],w=w[ix],eps=eps[:,perm],mask=mask[ix],back=back[ix],block=block[perm],permutation=perm)
    assert is_dag(d['w']!=0)
    np.testing.assert_allclose(d['x']@(np.eye(n)-d['w']),d['eps'],atol=1e-12)
    return d

class FollowupSolver(LinearAblationSolver):
    def __init__(self,cfg,x,mask,kind='none',block=None):
        super().__init__(cfg,device='cpu');self.kind=kind;self.d=x.shape[1]
        self.eye=torch.eye(self.d,dtype=torch.float64);self.mask=torch.as_tensor(mask,dtype=torch.float64)
        xc=torch.as_tensor(x,dtype=torch.float64);xc=xc-xc.mean(0,keepdim=True);self.cov=xc.T@xc/len(x)
        self.head_cfg=[replace(cfg,smnc_gamma=g) for g in (0.,1.)]
        self.block=np.asarray(block) if block is not None else np.full(self.d,-1)
        self.diagnostics=[];self.zero_matches=0
    def initial(self):return torch.zeros_like(self.eye),torch.full_like(self.eye,self.cfg.z_init_offdiag)*self.mask
    def closure(self,z,gamma):
        dtype=torch.float32 if self.cfg.head_dtype=='float32' else torch.float64
        masked=z.to(dtype).masked_fill(self.mask==0,-1e20)
        return cycle_loss(masked,self.head_cfg[gamma])
    def gradient_pair(self,z):
        with torch.enable_grad():
            q=z if z.requires_grad else z.detach().clone().requires_grad_(True)
            raw=self.closure(q,0);norm=self.closure(q,1)
            gr,=torch.autograd.grad(raw,q,retain_graph=True);gn,=torch.autograd.grad(norm,q,retain_graph=True)
        return raw,norm,gr.detach(),gn.detach()
    @staticmethod
    def match_ratio(gr,gn):
        nr=l2(gr);nn=l2(gn)
        if nr==0:
            if nn!=0:raise FloatingPointError('Raw gradient underflow: cannot honestly match a nonzero gradient')
            return 1.,True
        ratio=nn/nr
        if not math.isfinite(ratio):raise FloatingPointError('Unsafe gradient matching ratio')
        return ratio,False
    def _head(self,z):
        if self.kind=='raw_matched':
            raw,norm,gr,gn=self.gradient_pair(z);ratio,zero=self.match_ratio(gr,gn)
            self.zero_matches+=int(z.requires_grad and zero)
            return raw*ratio # ratio is a detached Python scalar; this is an adaptive-gradient control.
        return self.closure(z,1 if self.kind=='norm' else 0)
    def diagnose(self,m,z,mu,mc,s,label):
        a,w,g,dw,dg=self.build(m,z);raw,norm,gr,gn=self.gradient_pair(z)
        nr=l2(gr);nn=l2(gn)
        ratio=nn/nr if nr else 1. if nn==0 else None
        if ratio is not None and not math.isfinite(ratio):ratio=None
        cosine=float(((gr/nr)*(gn/nn)).sum()) if nr>0 and nn>0 else None
        gd=(-mu*(self.cov@(self.eye-a)))*w*dg
        row=dict(label=label,updates=self.total_updates,mu=mu,mc=mc,s=s,raw_loss=float(raw.detach()),norm_loss=float(norm.detach()),raw_grad=nr,norm_grad=nn,match_ratio=ratio,cosine=cosine,data_gate_grad=float(gd.norm()),effective_edge_max=float(a.abs().max()),gate_mean=float(g[self.mask.bool()].mean()))
        for k in sorted(set(self.block)-{-1}):
            ix=torch.as_tensor((self.block[:,None]==k)&(self.block[None,:]==k))
            row[f'block_{k}_raw_grad']=l2(gr[ix]);row[f'block_{k}_norm_grad']=l2(gn[ix])
            row[f'block_{k}_matched_raw_grad']=l2(gr[ix])*ratio if ratio is not None else None
        self.diagnostics.append(row)
    def stages(self,m,z,start,stop,alpha,delayed):
        c=self.cfg
        for j in range(start,stop):
            mu=c.mu_init;mc_base=alpha
            for _ in range(j):mu*=c.mu_factor;mc_base*=c.mu_cycle_factor
            ramp=(0. if j==0 else .5 if j==1 else 1.) if delayed else 1.
            mc=mc_base*ramp;s0=c.s[j]
            self.diagnose(m,z,mu,mc,s0,f'stage_{j+1}_start')
            steps=c.max_iter if j==c.T-1 else c.warm_iter;s,lr=s0,c.lr
            for retry in range(c.max_retry):
                mn,zn,ok,lr_end,updates,reason=super()._stage(m,z,mu,mc,s,steps,lr,j+1,retry)
                self.attempts.append(dict(stage=j+1,retry=retry,s=s,lr_start=lr,lr_end=lr_end,updates=updates,success=ok,reason=reason))
                if ok:m,z=mn,zn;break
                if reason=='nonfinite_gradient':raise FloatingPointError(reason)
                s+=c.s_increase;lr*=c.lr_shrink
                if lr<=c.lr_min:raise RuntimeError('Learning rate floor')
            else:raise RuntimeError(f'Stage {j+1} exhausted retries')
            self.diagnose(m,z,mu,mc,s,f'stage_{j+1}_end')
        return m,z

def worker(task):
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    start=time.monotonic();path=Path(task['target']);path.mkdir(parents=True,exist_ok=False)
    result={k:v for k,v in task.items() if k not in ('config',)}
    try:
        assert sha(task['data'])==task['data_sha256'];data=np.load(task['data'])
        c=AblationConfig(**task['config']);solver=FollowupSolver(c,data['x'],data['mask'],task['kind'],data['block'])
        m,z=solver.initial();solver.A_init=solver.build(m,z)[0].clone()
        checkpoint=task.get('checkpoint');prefix=0
        if checkpoint:
            assert sha(checkpoint)==task['checkpoint_sha256'];cp=np.load(checkpoint)
            m=torch.from_numpy(cp['m']).clone();z=torch.from_numpy(cp['z']).clone();prefix=int(cp['updates'])
            result['branch_start_sha256']=hashlib.sha256(m.numpy().tobytes()+z.numpy().tobytes()).hexdigest()
        if task['phase'].endswith('warm'):
            m,z=solver.stages(m,z,0,1,0.,False)
        else:
            m,z=solver.stages(m,z,1 if checkpoint else 0,c.T,task['alpha'],task['delayed'])
        a,w,g,_,_=solver.build(m,z);a=a.numpy()
        np.savez_compressed(path/'fit.npz',estimate=a,weight=w.numpy(),gate=g.numpy(),m=m.numpy(),z=z.numpy(),updates=solver.total_updates)
        base,thresholds=metrics(data['w'],a)
        block_rows=[]
        for k in sorted(set(data['block'])-{-1}):
            core=(data['block'][:,None]==k)&(data['block'][None,:]==k);truth=(data['w']!=0)&core;back=data['back']&core
            for t in (.01,.03,.05,.1,.2):
                pred=abs(a)>t
                block_rows.append(dict(block=int(k),length=int((data['block']==k).sum()),threshold=t,true_retained=float(pred[truth].mean()),back_edges=int(back.sum()),back_removed=float((~pred[back]).mean()) if back.any() else None,back_gate_mean=float(g.numpy()[back].mean()) if back.any() else None))
        dump(path/'trace.json',dict(history=solver.history,attempts=solver.attempts,diagnostics=solver.diagnostics))
        result.update(status='complete',seconds=time.monotonic()-start,config=asdict(c),updates=solver.total_updates,prefix_updates=prefix,total_updates=prefix+solver.total_updates,collapsed=bool(abs(a).max()<1e-6),max_abs_estimate=float(abs(a).max()),zero_gradient_matches=solver.zero_matches,thresholds=thresholds,blocks=block_rows,**base)
        assert np.count_nonzero(a[~data['mask']])==0
    except Exception:result.update(status='failed',seconds=time.monotonic()-start,error=traceback.format_exc())
    dump(path/'metrics.json',result);return result
