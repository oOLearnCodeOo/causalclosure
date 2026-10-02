#!/usr/bin/env python
"""Paired partial-observation chain experiment using the existing SMNC solver."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPECTED = Path('/scratch/sfeng51/SMNC_proj/CausalClosure').resolve()
if ROOT != EXPECTED:
    raise RuntimeError('This runner is restricted to the authorized CausalClosure folder')
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'experiments/component_ablation'))
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from smnc_linear_ablation import AblationConfig, LinearAblationSolver, variant_config
METHODS = ('dagma', 'bounded_wg', 'closure_raw', 'smnc')
THRESHOLDS = (0.01, 0.03, 0.05, 0.1, 0.2)

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')

def sem_cov(w, variance):
    transfer = np.linalg.inv(np.eye(len(w)) - w.T)
    return (transfer * variance) @ transfer.T

def projected_chain(nodes, a):
    nodes = np.asarray(nodes, dtype=int)
    ordered = np.sort(nodes)
    pos = {int(node): i for i, node in enumerate(nodes)}
    w = np.zeros((len(nodes), len(nodes)))
    variance = np.zeros(len(nodes))
    variance[pos[int(ordered[0])]] = sum(a ** (2*k) for k in range(int(ordered[0]) + 1))
    for left, right in zip(ordered[:-1], ordered[1:]):
        gap = int(right-left)
        w[pos[int(left)], pos[int(right)]] = a ** gap
        variance[pos[int(right)]] = sum(a ** (2*k) for k in range(gap))
    return w, variance

def make_data(seed, n, d, a, fractions):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    for j in range(1, d):
        x[:, j] += a*x[:, j-1]
    full_w = np.diag(np.full(d-1, a), 1)
    cov = sem_cov(full_w, np.ones(d))
    select = rng.permutation(d)
    column_order = rng.permutation(d)
    datasets = []
    for fraction in fractions:
        m = int(round(d*fraction))
        selected = set(select[:m].tolist())
        nodes = np.array([v for v in column_order if v in selected])
        w, variance = projected_chain(nodes, a)
        np.testing.assert_allclose(sem_cov(w, variance), cov[np.ix_(nodes,nodes)], rtol=1e-11, atol=1e-11)
        assert np.count_nonzero(w) == m-1
        gaps = np.diff(np.sort(nodes))
        datasets.append(dict(fraction=fraction, x=x[:,nodes], nodes=nodes, w=w,
                             variance=variance, gaps=gaps))
    return x, full_w, datasets

def average_precision(truth, score):
    truth, score = np.asarray(truth, bool).ravel(), np.asarray(score, float).ravel()
    order = np.argsort(-score, kind='stable')
    y, s = truth[order], score[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s)-1]
    tp = np.cumsum(y)[ends]
    positives = int(truth.sum())
    return float(np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/positives) if positives else 0.0

def is_dag(adj):
    indegree = adj.sum(0).astype(int)
    ready = list(np.flatnonzero(indegree == 0))
    visited = 0
    while ready:
        node = ready.pop(); visited += 1
        for child in np.flatnonzero(adj[node]):
            indegree[child] -= 1
            if indegree[child] == 0: ready.append(int(child))
    return visited == len(adj)

def metrics(w, estimate):
    truth = w != 0
    score = np.abs(estimate).copy()
    np.fill_diagonal(score, 0)
    offdiag = ~np.eye(len(w), dtype=bool)
    upper = np.triu(np.ones_like(truth), 1).astype(bool)
    skeleton = truth | truth.T
    out = dict(directed_ap=average_precision(truth[offdiag],score[offdiag]),
               skeleton_ap=average_precision(skeleton[upper],np.maximum(score,score.T)[upper]),
               directed_prevalence=float(truth[offdiag].mean()))
    records = []
    for threshold in THRESHOLDS:
        pred = (score > threshold) & offdiag
        tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
        sk_pred = pred | pred.T
        stp = int((sk_pred & skeleton)[upper].sum())
        sfp = int((sk_pred & ~skeleton)[upper].sum())
        sfn = int((~sk_pred & skeleton)[upper].sum())
        # Edgewise SHD explicitly counts one reversed edge as two edits.
        records.append(dict(threshold=threshold, tp=tp, fp=fp, fn=fn,
            directed_f1=2*tp/max(2*tp+fp+fn,1), edgewise_shd=fp+fn,
            skeleton_f1=2*stp/max(2*stp+sfp+sfn,1), is_dag=is_dag(pred), edges=int(pred.sum())))
    return out, records

def job(task):
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1: torch.set_num_interop_threads(1)
    start = time.perf_counter()
    target = Path(task['target']); target.mkdir()
    base = dict(seed=task['seed'], fraction=task['fraction'], method=task['method'])
    try:
        data = np.load(task['data'])
        cfg = variant_config(AblationConfig(**task['config']), task['method'])
        torch.manual_seed(task['seed'])
        solver = LinearAblationSolver(cfg, device='cpu')
        estimate = solver.fit(data['x']).cpu().numpy()
        if not np.isfinite(estimate).all(): raise FloatingPointError('Nonfinite result')
        assert np.count_nonzero(solver.A_init.cpu().numpy()) == 0
        scores, threshold_rows = metrics(data['w'], estimate)
        np.savez_compressed(target/'fit.npz', estimate=estimate,
            gate=solver.G_est.cpu().numpy(), weight=solver.W_est.cpu().numpy())
        dump(target/'trace.json', dict(history=solver.history, attempts=solver.attempts))
        base.update(status='complete', variables=int(len(data['nodes'])),
            min_true_weight=float(np.min(np.abs(data['w'][data['w'] != 0]))),
            mean_gap=float(data['gaps'].mean()), updates=solver.total_updates,
            closure_grad_evals=solver.closure_grad_evals, config=asdict(cfg),
            seconds=time.perf_counter()-start, thresholds=threshold_rows, **scores)
    except Exception:
        base.update(status='failed', seconds=time.perf_counter()-start, error=traceback.format_exc())
    dump(target/'metrics.json',base)
    return base

def write_csv(path, rows):
    if not rows: return
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def summarize(out, results, args):
    ok = [r for r in results if r['status']=='complete']
    flat=[]
    for r in ok:
        for t in r['thresholds']:
            flat.append({k:r[k] for k in ('seed','fraction','variables','method','directed_ap','skeleton_ap','directed_prevalence','min_true_weight','mean_gap','updates','seconds')} | t)
    write_csv(out/'metrics.csv', flat)
    summary=[]; paired=[]
    for fraction in args.fractions:
        for method in args.methods:
            group=[r for r in ok if r['fraction']==fraction and r['method']==method]
            if not group: continue
            row=dict(fraction=fraction,variables=group[0]['variables'],method=method,completed=len(group))
            for key in ('directed_ap','skeleton_ap'):
                vals=[r[key] for r in group]
                row[key+'_mean']=float(np.mean(vals))
                row[key+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else 0.0
            row['f1_at_0_1_mean']=float(np.mean([t['directed_f1'] for r in group for t in r['thresholds'] if t['threshold']==0.1]))
            summary.append(row)
        for seed in args.seeds:
            match={r['method']:r for r in ok if r['fraction']==fraction and r['seed']==seed}
            if 'closure_raw' in match and 'smnc' in match:
                paired.append(dict(fraction=fraction,seed=seed,
                    directed_ap_delta=match['smnc']['directed_ap']-match['closure_raw']['directed_ap'],
                    skeleton_ap_delta=match['smnc']['skeleton_ap']-match['closure_raw']['skeleton_ap']))
    write_csv(out/'summary.csv',summary); write_csv(out/'paired_normalization.csv',paired)
    lines=['# Partial-observation chain pilot','',
        f'Completed {len(ok)}/{len(results)} fits. Full nodes={args.nodes}, samples={args.samples}, coefficient={args.coefficient}.',
        'One full dataset per seed; nested random subsets and shuffled columns are shared by all methods.',
        'The existing component-ablation solver is imported without modification. Raw and normalized closure differ only in gamma.',
        f'Training budget: warm_iter={args.warm_iter}, max_iter={args.max_iter}, five stages. This is a pilot, not a claim of convergence.',
        f'Penalty schedule: mu_init={args.mu_init}, mu_factor=0.1; mu_cycle={args.mu_cycle}, mu_cycle_factor={args.cycle_decay}.',
        '', '|Retained|Method|Directed AP mean (SD)|Skeleton AP mean (SD)|F1 at 0.1|', '|---|---|---:|---:|---:|']
    for r in summary:
        lines.append(f"|{r['variables']}/{args.nodes}|{r['method']}|{r['directed_ap_mean']:.4f} ({r['directed_ap_sd']:.4f})|{r['skeleton_ap_mean']:.4f} ({r['skeleton_ap_sd']:.4f})|{r['f1_at_0_1_mean']:.4f}|")
    lines += ['', '## Paired normalized minus raw closure', '', '|Retained fraction|AP delta mean|SD across paired seeds|Wins / ties / losses|','|---|---:|---:|---|']
    for fraction in args.fractions:
        vals=np.array([r['directed_ap_delta'] for r in paired if r['fraction']==fraction])
        if len(vals):
            sd=float(np.std(vals,ddof=1)) if len(vals)>1 else 0
            lines.append(f'|{fraction}|{vals.mean():.5f}|{sd:.5f}|{int((vals>1e-8).sum())} / {int((abs(vals)<=1e-8).sum())} / {int((vals < -1e-8).sum())}|')
    lines += ['', '## Interpretation and limitations', '',
        'For X[j] = a X[j-1] + eps[j], marginalizing intermediate chain nodes yields an edge a**gap between consecutive retained nodes. The omitted innovations aggregate into independent noises with variance sum(a**(2*k), k=0..gap-1). The first retained node also includes all upstream noise. Population covariance equality is tested for every subset.',
        'The target is this marginal chain, not the induced submatrix of the original adjacency, and not its transitive closure. This construction does not extend to a general DAG without accounting for latent confounding.',
        'Fewer retained nodes can produce weaker effective edges, but also change dimension, sparsity, innovation variances, and the number of closure rounds. Compare methods within each paired subset; a cross-fraction difference alone does not identify a normalization mechanism.',
        'A fixed threshold can remove true small coefficients. AP is therefore the primary metric; metrics.csv includes five fixed thresholds, with no oracle threshold selection. AP prevalence also changes with dimension and is recorded.',
        'A Gaussian chain does not identify causal direction from conditional independences alone; directed recovery additionally reflects the score and noise assumptions. Skeleton AP is reported separately. No standardization is applied.',
        'Existing closure recurrence has K=ceil(log2(m)) rounds and uses softplus(u_K / 2**(gamma*K)) on diagonal entries. For negative u_K, normalization makes saturated penalties less tiny but includes a 1/2**K gradient factor. It changes regularization sensitivity, not the information in the observations. A stable advantage must be established empirically across seeds, penalty strengths, and training budgets.',
        'All data, source snapshots, exact configs, estimates, traces, failures, and paired differences are saved in this directory. No existing experiment files were overwritten.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    try:
        os.environ['MPLCONFIGDIR']=str(out/'matplotlib_cache')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True)
        for ax,key,title in zip(axes,('directed_ap','skeleton_ap'),('Directed edge AP','Skeleton AP')):
            for method in args.methods:
                rows=[r for r in summary if r['method']==method]
                ax.errorbar([r['fraction'] for r in rows],[r[key+'_mean'] for r in rows],
                    yerr=[r[key+'_sd'] for r in rows],marker='o',capsize=3,label=method)
            ax.set(title=title,xlabel='Fraction of variables retained',ylim=(-0.02,1.04),xticks=args.fractions)
            ax.grid(alpha=.2)
        axes[0].set_ylabel('Mean AP; bars show SD across seeds'); axes[1].legend(fontsize=8)
        fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    except Exception as exc:
        (out/'plot_error.txt').write_text(repr(exc))
    return summary

def self_test():
    for a in (0.25,0.8,-0.7):
        for seed in range(5):
            x,w,sets=make_data(seed,100,16,a,(1.,.75,.5,.25))
            for large,small in zip(sets[:-1],sets[1:]):
                assert set(small['nodes']) <= set(large['nodes'])
                np.testing.assert_array_equal(small['x'],x[:,small['nodes']])
    assert average_precision([1,0],[.5,.5])==.5
    assert average_precision([0,1],[.1,.9])==1
    w=np.diag([.8,.8],1)
    score,rows=metrics(w,w.T)
    assert score['skeleton_ap']==1 and rows[3]['edgewise_shd']==4
    assert rows[3]['directed_f1']==0
    assert is_dag(w != 0) and not is_dag((w+w.T)!=0)
    print('SELF_TEST_PASS: marginal covariance, nested pairing, tied AP, reversal metrics, DAG check',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nodes',type=int,default=16); p.add_argument('--samples',type=int,default=2000)
    p.add_argument('--coefficient',type=float,default=.8)
    p.add_argument('--fractions',type=float,nargs='+',default=[1.,.75,.5,.25])
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(5)))
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--warm-iter',type=int,default=5000);p.add_argument('--max-iter',type=int,default=10000)
    p.add_argument('--mu-init',type=float,default=10.);p.add_argument('--mu-cycle',type=float,default=1.)
    p.add_argument('--cycle-decay',type=float,default=1.)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--output',type=Path)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test: self_test(); return
    if args.nodes<4 or args.samples<2 or not 0<abs(args.coefficient)<1: p.error('Use nodes>=4, samples>=2, 0<abs(coefficient)<1')
    if args.workers<1 or len(set(args.seeds))!=len(args.seeds): p.error('Invalid workers or duplicate seeds')
    counts=[round(args.nodes*f) for f in args.fractions]
    if any(not 0<f<=1 or abs(args.nodes*f-round(args.nodes*f))>1e-8 for f in args.fractions) or min(counts)<2 or len(set(counts))!=len(counts): p.error('Fractions must give distinct integer node counts >=2')
    out=(args.output or ROOT/'results'/('partial_observation_chain_'+time.strftime('%Y%m%d_%H%M%S'))).resolve()
    if not out.is_relative_to((ROOT/'results').resolve()): p.error('Output must be inside CausalClosure/results')
    out.mkdir(parents=True,exist_ok=False)
    cache=out/'runtime';cache.mkdir();os.environ['TMPDIR']=str(cache)
    os.environ['MPLCONFIGDIR']=str(cache/'matplotlib')
    cfg=AblationConfig(warm_iter=args.warm_iter,max_iter=args.max_iter,mu_init=args.mu_init,
        mu_cycle=args.mu_cycle,mu_cycle_factor=args.cycle_decay,checkpoint=1000)
    cfg.validate()
    snapshots=out/'source';snapshots.mkdir()
    sources=[Path(__file__).resolve(),ROOT/'experiments/component_ablation/smnc_linear_ablation.py']
    hashes={str(source.relative_to(ROOT)):hashlib.sha256(source.read_bytes()).hexdigest() for source in sources}
    for source in sources: (snapshots/source.name).write_bytes(source.read_bytes())
    dump(out/'manifest.json',dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        base_config=asdict(cfg),source_sha256=hashes,python=sys.version,numpy=np.__version__,
        slurm_job=os.environ.get('SLURM_JOB_ID'),full_node_indices='zero-based; matrix row=source, column=target'))
    tasks=[]
    for seed in args.seeds:
        folder=out/f'seed_{seed}';folder.mkdir()
        x,w,sets=make_data(seed,args.samples,args.nodes,args.coefficient,args.fractions)
        np.savez_compressed(folder/'full_data.npz',x=x,w=w)
        for subset in sets:
            target=folder/f"observed_{len(subset['nodes'])}";target.mkdir()
            np.savez_compressed(target/'data.npz',**subset)
            for method in args.methods:
                tasks.append(dict(seed=seed,fraction=subset['fraction'],method=method,
                    data=str(target/'data.npz'),target=str(target/method),config=asdict(cfg)))
    results=[]
    dump(out/'STATUS.json',dict(status='running',completed=0,total=len(tasks)))
    print(f'RUN {out} | {len(tasks)} fits | workers={args.workers}',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(job,task) for task in tasks]
        for future in as_completed(futures):
            result=future.result();results.append(result)
            dump(out/'STATUS.json',dict(status='running',finished=len(results),failed=sum(r['status']=='failed' for r in results),total=len(tasks)))
            print(f"{len(results)}/{len(tasks)} {result['status']} seed={result['seed']} fraction={result['fraction']} {result['method']} AP={result.get('directed_ap',-1):.4f}",flush=True)
    summary=summarize(out,results,args)
    failed=sum(r['status']=='failed' for r in results)
    dump(out/'STATUS.json',dict(status='complete' if not failed else 'complete_with_failures',finished=len(results),failed=failed,total=len(tasks)))
    for row in summary: print(row,flush=True)
    print('RESULTS',out,flush=True)
    if failed: raise SystemExit(1)

if __name__=='__main__': main()
