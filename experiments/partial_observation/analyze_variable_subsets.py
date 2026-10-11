#!/usr/bin/env python
"""Explain the paired runs without modifying their training outputs."""
import csv, hashlib, json, math, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
assert ROOT==Path('/scratch/sfeng51/SMNC_proj/CausalClosure').resolve()
sys.dont_write_bytecode=True
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,str(ROOT/'experiments/partial_observation'))
from run_variable_subsets import sem_cov, write_csv
import numpy as np
import torch
from smnc_linear_ablation import AblationConfig, cycle_loss

def main():
    pilot=ROOT/'results/partial_observation_chain_20260928_pilot'
    matched=ROOT/'results/partial_observation_chain_20260928_matched_decay'
    for folder in (pilot,matched):
        state=json.loads((folder/'STATUS.json').read_text())
        if state['status']!='complete': raise RuntimeError(f'{folder.name}: {state}')
    assert json.loads((pilot/'STATUS.json').read_text())['finished']==80
    assert json.loads((matched/'STATUS.json').read_text())['finished']==40
    for folder in (pilot,matched):
        for data_path in folder.glob('seed_*/observed_*/data.npz'):
            configs=[]
            for method in ('closure_raw','smnc'):
                result=json.loads((data_path.parent/method/'metrics.json').read_text())
                assert result['status']=='complete' and result['updates']>=30000
                cfg=result['config'].copy(); cfg.pop('smnc_gamma'); configs.append(cfg)
            assert configs[0]==configs[1]
    manifest=json.loads((pilot/'manifest.json').read_text())
    for relative,expected in manifest['source_sha256'].items():
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected
    # Exact data equality across the two independent scheduler runs.
    diagnostics=[]
    for path in sorted(pilot.glob('seed_*/observed_*/data.npz')):
        other=matched/path.relative_to(pilot)
        left,right=np.load(path),np.load(other)
        for key in left.files: np.testing.assert_array_equal(left[key],right[key])
        cov=sem_cov(left['w'],left['variance'])
        src,dst=np.nonzero(left['w'])
        rho=cov[src,dst]/np.sqrt(cov[src,src]*cov[dst,dst])
        info=-.5*np.log1p(-rho**2)
        diagnostics.append(dict(seed=int(path.parent.parent.name.split('_')[-1]),
            fraction=float(left['fraction']),variables=len(left['nodes']),
            original_nodes_1based=' '.join(str(int(v)+1) for v in left['nodes']),
            gaps=' '.join(str(int(v)) for v in left['gaps']),
            mean_gap=float(left['gaps'].mean()), min_effective_weight=float(abs(left['w'][src,dst]).min()),
            mean_adjacent_abs_correlation=float(abs(rho).mean()),
            min_adjacent_abs_correlation=float(abs(rho).min()),
            mean_adjacent_mutual_information_nats=float(info.mean())))
    write_csv(pilot/'data_diagnostics.csv',diagnostics)
    torch.set_num_threads(1)
    gradient=[]
    for m in (16,12,8,4):
        for gate in (.01,.1,.5):
            for gamma in (0.,1.):
                cfg=AblationConfig(smnc_gamma=gamma,head_dtype='float64')
                z=torch.full((m,m),math.log(gate/(1-gate)),dtype=torch.float64,requires_grad=True)
                loss=cycle_loss(z,cfg)
                grad,=torch.autograd.grad(loss,z)
                gradient.append(dict(variables=m,uniform_gate=gate,gamma=gamma,
                    closure_rounds=math.ceil(math.log2(m)),loss=float(loss.detach()),
                    logit_gradient_frobenius_norm=float(torch.linalg.vector_norm(grad))))
    write_csv(pilot/'normalization_gradient_diagnostic.csv',gradient)
    summaries={}
    for name,folder in (('default weight schedule',pilot),('synchronized-decay schedule',matched)):
        with (folder/'summary.csv').open() as stream: summaries[name]=list(csv.DictReader(stream))
    lines=['# Randomly Retaining a Subset of Variables: Server Experiment Results','',
        'This round found no stable evidence that "the fewer variables retained, the greater normalization\'s advantage." Under the default schedule, normalized is clearly worse; after synchronized decay, the gap narrows substantially, but there is no gain that keeps increasing as the retention ratio decreases. This conclusion is limited to this chain model, these parameters, and this training budget.','',
        'Both sets of experiments are complete: 80 fits under the default schedule; 40 fits under the synchronized-decay control. Each set has 5 random seeds; there were also 8 short smoke runs that only checked the pipeline.',
        'The original chain has 16 variables, 2000 samples per dataset, and an original edge coefficient of 0.8; we retain 16, 12, 8, or 4 variables. The same seed uses nested random column subsets of the same full dataset, and all methods share the data and shuffled column order.',
        'Higher AP is better below. The only methodological difference between raw and normalized is gamma=0 / 1; between the two schedules, only mu_cycle_factor changes.',
        '', '|Variables retained|Default raw AP|Default normalized AP|Synchronized-decay raw AP|Synchronized-decay normalized AP|',
        '|---|---:|---:|---:|---:|']
    for fraction in (1.,.75,.5,.25):
        vals=[]
        for schedule in summaries:
            for method in ('closure_raw','smnc'):
                row=next(r for r in summaries[schedule] if float(r['fraction'])==fraction and r['method']==method)
                vals.append(f"{float(row['directed_ap_mean']):.4f} ± {float(row['directed_ap_sd']):.4f}")
        lines.append('|'+str(round(16*fraction))+'/16|'+'|'.join(vals)+'|')
    lines += ['', '± is the standard deviation across seeds, not a confidence interval. Per-seed paired differences within each schedule are in paired_normalization.csv. The full four-method comparison, skeleton AP, and F1/SHD at different thresholds are in REPORT.md and metrics.csv.',
        '', '## After removing variables, what is the true graph?','',
        'For the current independent-noise linear chain, let the retained indices be s1 < s2 < ..., and let g be the gap between two adjacent retained variables; then the edge coefficient is 0.8^g. The unretained intermediate nodes are marginalized out, and the result is still a chain over the retained nodes; so if we retain 1, 3, 5, 7, the target is indeed 1→3→5→7. The edge weight is 0.8², not the original 0.8.',
        'The corresponding innovation noise is a weighted sum of the noise from the skipped steps, with variance sum(k=0..g-1) 0.8^(2k). The first retained node also includes all the noise before it. Different intervals use disjoint original independent noise terms, so these innovation noise terms remain independent.',
        'Each subset was verified: the population covariance computed from the marginal graph and aggregated noise matches the corresponding submatrix of the full data\'s population covariance exactly (numerical tolerance 1e-11). A general DAG may produce hidden common causes, so this chain-graph conclusion cannot be directly applied there.',
        '', '## The mathematical relationship between "weakening information" and normalization','',
        'In this data model, spanning more nodes generally reduces the correlation between retained variables. data_diagnostics.csv saves the population correlation and the pairwise mutual information I=-0.5 log(1-rho²) (in nats) for each subset, so one can directly verify whether the information actually weakens.',
        'The current code\'s normalization acts on the closure score, not on standardizing the input data. The closure has K=ceil(log2(m)) rounds; with gamma=1, the final score u is divided by c=2^K; with gamma=0, c=1. The penalty for each diagonal term is softplus(u/c), whose derivative with respect to u is sigmoid(u/c)/c.',
        'When u is very negative, the unnormalized gradient is approximately exp(u), while the normalized gradient is approximately exp(u/c)/c, which may mitigate an overly small gradient; but when u is close to 0, normalization instead shrinks the gradient by roughly a factor of c. So "weaker information" does not directly imply "normalization is better."',
        'Here c is the maximum propagation scale, not the actual length of each individual path; the closure also includes shorter paths and a smooth maximum. normalization_gradient_diagnostic.csv directly computes the actual gradients of the two penalties using the same set of uniform gate values, to help explain the numerical mechanism. The magnitude of the gate values should not be directly equated with data correlation.',
        'Normalization does not add information to the observed data itself. It changes the sensitivity of the structural penalty and the optimization trajectory; whether it ultimately helps recovery depends on the original signal, sample size, noise model, structural-term weight, and whether training is sufficient.',
        '', '## Why add a supplementary weight-schedule control?','',
        'In the existing default setting, the data-term coefficient mu is 10, 1, 0.1, 0.01, 0.001, while the structural-term coefficient mc is always 1. The ratio of the two coefficients ranges from 0.1 to 1000. The synchronized-decay control sets mc to 1, 0.1, 0.01, 0.001, 0.0001, keeping the coefficient ratio at 0.1; this does not guarantee that the two actual gradient norms are equal.',
        'Raw and normalized are still compared at matched weights. The supplementary control is used to determine whether the observed phenomenon is sensitive to the training schedule, not to cherry-pick the single best seed or threshold.',
        '', '## Bounds on the conclusion','',
        'This is a small experiment with 30000 planned updates, fewer than the existing implementation\'s default of 90000 updates; this does not claim that optimization has converged or that any method is generally better. Retries, the actual number of updates, and the full training log are all saved.',
        'The retention ratio simultaneously changes dimensionality, edge count, effective edge weight, noise variance, and the number of closure rounds, so it tests "overall performance in the partial-variable setting"; to test the weak-information mechanism in isolation, one should instead fix the number of retained variables and vary only the gap or the noise.',
        'The conditional-independence relations of a Gaussian observational chain alone cannot uniquely determine all orientations. The orientation results also depend on the fitting objective and the noise assumptions; hence skeleton AP is also reported. The baseline positive-class proportion for AP also changes with dimension, so the method differences within the same subset should be compared first.',
        'A fixed threshold may delete genuinely weak true edges, so the primary comparison uses threshold-free AP, with results at five thresholds also kept. The true graph was not used to pick the best threshold, nor was the true ordering given to the solver.',
        '', '## Files and verification','',
        'Code was only added under CausalClosure/experiments/partial_observation; results are written only into CausalClosure/results. No files were deleted in this round, and the existing solver was not modified. The input data and true graph for each of the two experiment sets have been checked element-wise for consistency; the SHA-256 of the source files before and after the run has also been checked.',
        'Main experiment directory: '+str(pilot), 'Synchronized-decay directory: '+str(matched),
        'Reproduction parameters, source code snapshot, input data, estimated matrices, failure status, and figures are all saved.']
    lines += ['', '## Did the retention ratio actually weaken the inter-variable information?', '', '|Variables retained|Mean absolute correlation of adjacent variables|Mean mutual information of adjacent variables (nats)|', '|---|---:|---:|']
    for fraction in (1.,.75,.5,.25):
        group=[r for r in diagnostics if r['fraction']==fraction]
        corr=np.mean([r['mean_adjacent_abs_correlation'] for r in group])
        info=np.mean([r['mean_adjacent_mutual_information_nats'] for r in group])
        lines.append(f'|{round(16*fraction)}/16|{corr:.4f}|{info:.4f}|')
    lines += ['', 'The above is first averaged over adjacent true edges within each subset, then averaged over the 5 seeds, using the generative model\'s population covariance. It measures the signal change produced by this particular sampling, rather than lumping together the correlations of all node pairs.']
    (pilot/'description_and_analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump=dict(source_unchanged=True,matched_data_identical=True,subsets_verified=len(diagnostics),
        primary_fits=80,sensitivity_fits=40,failed=0,diagnostic_rows=len(gradient))
    (pilot/'verification.json').write_text(json.dumps(dump,indent=2)+'\n')
    print('VERIFIED',dump)
    print('ANALYSIS',pilot/'description_and_analysis.md')


def finish_budget_checks():
    pilot=ROOT/'results/partial_observation_chain_20260928_pilot'
    rows=[]
    for label,base_suffix in [('default','pilot'),('matched','matched_decay')]:
        base=ROOT/('results/partial_observation_chain_20260928_'+base_suffix)
        longer=ROOT/('results/partial_observation_chain_20260928_budget_'+label)
        state=json.loads((longer/'STATUS.json').read_text())
        assert state['status']=='complete' and state['finished']==2 and state['failed']==0
        a=np.load(base/'seed_0/observed_4/data.npz');b=np.load(longer/'seed_0/observed_4/data.npz')
        for key in a.files: np.testing.assert_array_equal(a[key],b[key])
        for method in ('closure_raw','smnc'):
            left=json.loads((base/f'seed_0/observed_4/{method}/metrics.json').read_text())
            right=json.loads((longer/f'seed_0/observed_4/{method}/metrics.json').read_text())
            c1,c2=left['config'].copy(),right['config'].copy()
            c1.pop('warm_iter');c2.pop('warm_iter');assert c1==c2
            assert right['updates']>=90000
            rows.append(dict(schedule=label,method=method,seed=0,variables=4,
                ap_30000=left['directed_ap'],ap_90000=right['directed_ap'],
                skeleton_ap_30000=left['skeleton_ap'],skeleton_ap_90000=right['skeleton_ap']))
    write_csv(pilot/'budget_comparison.csv',rows)
    report=pilot/'description_and_analysis.md'
    lines=['','## Additional training-budget check (single seed, 4 variables retained)','',
        '|Schedule|Method|AP at 30000 updates|AP at 90000 updates|','|---|---|---:|---:|']
    for row in rows:
        lines.append(f"|{row['schedule']}|{row['method']}|{row['ap_30000']:.4f}|{row['ap_90000']:.4f}|")
    lines += ['', 'These 4 additional fits change only the training budget; the input data has been checked element-wise for consistency. They are a single-case robustness check and cannot substitute for a convergence conclusion across multiple seeds.']
    with report.open('a',encoding='utf-8') as stream: stream.write('\n'.join(lines)+'\n')
    verification=json.loads((pilot/'verification.json').read_text())
    verification.update(budget_fits=4,budget_data_identical=True,total_scientific_fits=124)
    verification['analysis_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (pilot/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    (pilot/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print('BUDGET_CHECK',rows)

def render_plots():
    pilot=ROOT/'results/partial_observation_chain_20260928_pilot'
    os.environ['MPLCONFIGDIR']=str(pilot/'matplotlib_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    all_rows=[]
    for suffix in ('pilot','matched_decay'):
        folder=ROOT/('results/partial_observation_chain_20260928_'+suffix)
        with (folder/'summary.csv').open() as stream: rows=list(csv.DictReader(stream))
        methods=list(dict.fromkeys(r['method'] for r in rows))
        fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True)
        for ax,key,title in zip(axes,('directed_ap','skeleton_ap'),('Directed edge AP','Skeleton AP')):
            ceiling=max(1.04,max(float(r[key+'_mean'])+float(r[key+'_sd']) for r in rows)+.04)
            for method in methods:
                rr=sorted([r for r in rows if r['method']==method],key=lambda r:float(r['fraction']))
                ax.errorbar([float(r['fraction']) for r in rr],[float(r[key+'_mean']) for r in rr],
                    yerr=[float(r[key+'_sd']) for r in rr],marker='o',capsize=3,label=method)
            ax.set(title=title,xlabel='Fraction of variables retained',ylim=(-.02,ceiling),xticks=[.25,.5,.75,1.])
            ax.axhline(1,color='gray',lw=.5,ls=':');ax.grid(alpha=.2)
        axes[0].set_ylabel('Mean AP; bars show SD across seeds');axes[1].legend(fontsize=8)
        fig.tight_layout();fig.savefig(folder/'comparison.png',dpi=180);plt.close(fig)
        all_rows.append(rows)
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    ceiling=max(1.04,max(float(r['directed_ap_mean'])+float(r['directed_ap_sd']) for rows in all_rows for r in rows)+.04)
    for ax,rows,title in zip(axes,all_rows,('Default penalty schedule','Matched penalty decay')):
        for method in ('closure_raw','smnc'):
            rr=sorted([r for r in rows if r['method']==method],key=lambda r:float(r['fraction']))
            ax.errorbar([float(r['fraction']) for r in rr],[float(r['directed_ap_mean']) for r in rr],
                yerr=[float(r['directed_ap_sd']) for r in rr],marker='o',capsize=3,label=method)
        ax.set(title=title,xlabel='Fraction of variables retained',ylim=(-.02,ceiling),xticks=[.25,.5,.75,1.])
        ax.axhline(1,color='gray',lw=.5,ls=':');ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel('Directed AP (mean and SD; 5 paired seeds)')
    fig.tight_layout();fig.savefig(pilot/'schedule_comparison.png',dpi=180);plt.close(fig)
    print('PLOTS_VERIFIED_RANGE: all mean +/- SD endpoints visible')

if __name__=='__main__':
    main()
    finish_budget_checks()
    render_plots()

