#!/usr/bin/env python
"""Read the completed registered study; never tune on held-out outcomes."""
import argparse,csv,hashlib,json,os,sys
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
assert ROOT==Path('/scratch/sfeng51/SMNC_proj/CausalClosure').resolve()
METHODS=('bounded_wg','closure_raw','smnc')

def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def save_json(path,value): path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def save_csv(path,rows):
    if not rows: return
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def mean_sd(values):
    a=np.asarray(values,dtype=float)
    return float(a.mean()),float(a.std(ddof=1)) if len(a)>1 else 0.
def paired_stats(values):
    a=np.asarray(values,dtype=float)
    rng=np.random.default_rng(872310)
    draws=rng.integers(len(a),size=(20000,len(a)))
    lo,hi=np.quantile(a[draws].mean(1),[.025,.975])
    return dict(n=len(a),mean=float(a.mean()),sd=float(a.std(ddof=1)) if len(a)>1 else 0.,
        ci_low=float(lo),ci_high=float(hi),wins=int((a>1e-6).sum()),ties=int((abs(a)<=1e-6).sum()),losses=int((a < -1e-6).sum()))
def threshold_record(row,threshold): return next(t for t in row['thresholds'] if t['threshold']==threshold)
def record_key(r): return r['family'],r['strength'],r['seed'],r['method'],r['alpha']

def analyze(out):
    status=read(out/'STATUS.json');manifest=read(out/'manifest.json')
    if status['status'] not in ('complete','complete_with_failures'): raise RuntimeError(status)
    locked=read(out/'selection.json');selection=locked['selection']
    assert locked['locked_before_test'] and sha(out/'selection.json')==status['selection_sha256']
    for relative,expected in manifest['source_sha256'].items(): assert sha(ROOT/relative)==expected,relative
    validation=read(out/'validation_results.json');tests=read(out/'test_results.json')
    budget=read(out/'budget_results.json') if (out/'budget_results.json').exists() else []
    assert not set(manifest['validation_seeds'])&set(manifest['test_seeds'])
    assert all(r['seed'] in manifest['validation_seeds'] and r['phase']=='validation' for r in validation)
    assert all(r['seed'] in manifest['test_seeds'] and r['phase']=='test' for r in tests)
    failures=[r for r in validation+tests+budget if r['status']!='complete']
    save_json(out/'failures.json',failures)
    lookup={record_key(r):r for r in tests}
    assert len(lookup)==len(tests)
    summaries=[];paired=[];per_seed=[];data_summary=[]
    for family in manifest['families']:
        for strength in manifest['strengths']:
            for seed in manifest['test_seeds']:
                selected={m:lookup[family,strength,seed,m,selection[family][m]['alpha']] for m in METHODS}
                anchor={m:lookup[family,strength,seed,m,.1] for m in ('closure_raw','smnc')}
                required=list(selected.values())+list(anchor.values())
                assert all(r['status']=='complete' for r in required),'Required test fit failed; do not omit failed seeds'
                assert len({r['data_sha256'] for r in required})==1
                data_path=out/'data'/family/f'b_{strength:.2f}'/f'seed_{seed}.npz'
                assert sha(data_path)==required[0]['data_sha256']
                c0,c1=anchor['closure_raw']['config'].copy(),anchor['smnc']['config'].copy()
                c0.pop('smnc_gamma');c1.pop('smnc_gamma');assert c0==c1
                for method,row in selected.items():
                    t=threshold_record(row,selection[family][method]['threshold'])
                    fixed=threshold_record(row,.05)
                    artifact_path=Path(row['target'])/'fit.npz'
                    assert artifact_path.resolve().is_relative_to(out)
                    with np.load(artifact_path) as fit, np.load(data_path) as data:
                        truth=data['w']!=0;offdiag=~np.eye(len(truth),dtype=bool)
                        gate=fit['gate'];weight=fit['weight']
                        gate_true=float(gate[truth].mean());gate_false=float(gate[offdiag & ~truth].mean())
                        weight_true=float(abs(weight)[truth].mean())
                        weight_saturation=float((abs(weight)[truth]>.99*row['config']['w_bound']).mean())
                    per_seed.append(dict(family=family,strength=strength,seed=seed,method=method,alpha=row['alpha'],
                        threshold=t['threshold'],directed_ap=row['directed_ap'],skeleton_ap=row['skeleton_ap'],
                        directed_f1=t['directed_f1'],skeleton_f1=t['skeleton_f1'],edgewise_shd=t['edgewise_shd'],
                        dag=int(t['is_dag']),f1_at_005=fixed['directed_f1'],collapsed=int(row['collapsed']),
                        max_abs_estimate=row['max_abs_estimate'],updates=row['updates'],seconds=row['seconds'],
                        gate_true_mean=gate_true,gate_false_mean=gate_false,weight_true_abs_mean=weight_true,weight_saturation_rate=weight_saturation))
                comparisons=[('tuned_norm_minus_raw',selected['smnc'],selected['closure_raw']),
                    ('tuned_norm_minus_baseline',selected['smnc'],selected['bounded_wg']),
                    ('tuned_raw_minus_baseline',selected['closure_raw'],selected['bounded_wg']),
                    ('anchor_norm_minus_raw',anchor['smnc'],anchor['closure_raw'])]
                for name,left,right in comparisons:
                    paired.append(dict(family=family,strength=strength,seed=seed,comparison=name,
                        directed_ap_delta=left['directed_ap']-right['directed_ap'],
                        skeleton_ap_delta=left['skeleton_ap']-right['skeleton_ap'],
                        common_f1_delta=threshold_record(left,.05)['directed_f1']-threshold_record(right,.05)['directed_f1']))
            for method in METHODS:
                rows=[r for r in per_seed if r['family']==family and r['strength']==strength and r['method']==method]
                item=dict(family=family,strength=strength,method=method,alpha=selection[family][method]['alpha'],
                          threshold=selection[family][method]['threshold'],seeds=len(rows))
                for key in ('directed_ap','skeleton_ap','directed_f1','skeleton_f1','edgewise_shd','f1_at_005','seconds','updates','gate_true_mean','gate_false_mean','weight_true_abs_mean','weight_saturation_rate'):
                    item[key+'_mean'],item[key+'_sd']=mean_sd([r[key] for r in rows])
                item['dag_rate']=float(np.mean([r['dag'] for r in rows]));item['collapsed']=sum(r['collapsed'] for r in rows)
                summaries.append(item)
            data_summary.append(dict(family=family,strength=strength,mean_parent_r2=float(np.mean([
                lookup[family,strength,seed,'bounded_wg',0.]['mean_parent_r2'] for seed in manifest['test_seeds']])),
                true_edges=lookup[family,strength,manifest['test_seeds'][0],'bounded_wg',0.]['true_edges']))
    cell_pairs=[]
    names=list(dict.fromkeys(r['comparison'] for r in paired))
    for family in manifest['families']:
        for strength in manifest['strengths']:
            for name in names:
                group=[r for r in paired if r['family']==family and r['strength']==strength and r['comparison']==name]
                cell_pairs.append(dict(family=family,strength=strength,comparison=name,
                                      **paired_stats([r['directed_ap_delta'] for r in group])))
    overall=[]
    for name in names:
        for metric in ('directed_ap_delta','skeleton_ap_delta','common_f1_delta'):
            seed_means=[float(np.mean([r[metric] for r in paired if r['seed']==seed and r['comparison']==name])) for seed in manifest['test_seeds']]
            overall.append(dict(comparison=name,metric=metric,**paired_stats(seed_means)))
    trends=[]
    if len(manifest['strengths'])>1:
        x=-np.log2(np.asarray(manifest['strengths'],dtype=float));xc=x-x.mean()
        for comparison in ('tuned_norm_minus_raw','anchor_norm_minus_raw'):
            for scope in ['all']+manifest['families']:
                slopes=[]
                for seed in manifest['test_seeds']:
                    y=np.array([np.mean([r['directed_ap_delta'] for r in paired if r['seed']==seed and r['strength']==b and r['comparison']==comparison and (scope=='all' or r['family']==scope)]) for b in manifest['strengths']])
                    slopes.append(float(np.dot(xc,y-y.mean())/np.dot(xc,xc)))
                trends.append(dict(scope=scope,comparison=comparison,**paired_stats(slopes)))
        save_csv(out/'weak_signal_trend.csv',trends)
    save_csv(out/'test_selected_per_seed.csv',per_seed);save_csv(out/'test_summary.csv',summaries)
    save_csv(out/'test_paired.csv',paired);save_csv(out/'cell_paired_summary.csv',cell_pairs)
    save_csv(out/'overall_paired_summary.csv',overall);save_csv(out/'signal_diagnostics.csv',data_summary)
    all_thresholds=[]
    for r in tests:
        if r['status']=='complete':
            for t in r['thresholds']:
                all_thresholds.append({k:r[k] for k in ('family','strength','seed','method','alpha','directed_ap','skeleton_ap')}|t)
    save_csv(out/'test_all_thresholds.csv',all_thresholds)
    budget_rows=[]
    for row in budget:
        assert row['status']=='complete','Budget failure must be investigated'
        short=lookup[record_key(row)]
        assert row['data_sha256']==short['data_sha256']
        c0,c1=short['config'].copy(),row['config'].copy();c0.pop('warm_iter');c1.pop('warm_iter');assert c0==c1
        budget_rows.append({k:row[k] for k in ('family','strength','seed','method','alpha')}|
            dict(ap_30000=short['directed_ap'],ap_90000=row['directed_ap'],
                 skeleton_ap_30000=short['skeleton_ap'],skeleton_ap_90000=row['skeleton_ap'],
                 updates_90000=row['updates'],collapsed_90000=int(row['collapsed'])))
    save_csv(out/'budget_comparison.csv',budget_rows)
    budget_effects=[]
    for family in manifest['families']:
        for strength in (.4,.1):
            group=[r for r in budget_rows if r['family']==family and r['strength']==strength]
            if not group: continue
            for name,right_method in [('norm_minus_raw','closure_raw'),('norm_minus_baseline','bounded_wg')]:
                deltas=[]
                for seed in sorted({r['seed'] for r in group}):
                    left=next(r for r in group if r['seed']==seed and r['method']=='smnc')
                    right=next(r for r in group if r['seed']==seed and r['method']==right_method)
                    deltas.append((left['ap_30000']-right['ap_30000'],left['ap_90000']-right['ap_90000']))
                budget_effects.append(dict(family=family,strength=strength,comparison=name,seeds=len(deltas),
                    mean_delta_30000=float(np.mean([r[0] for r in deltas])),mean_delta_90000=float(np.mean([r[1] for r in deltas]))))
    save_csv(out/'budget_paired_effects.csv',budget_effects)
    primary=next(r for r in overall if r['comparison']=='tuned_norm_minus_raw' and r['metric']=='directed_ap_delta')
    versus_base=next(r for r in overall if r['comparison']=='tuned_norm_minus_baseline' and r['metric']=='directed_ap_delta')
    if manifest['smoke']: verdict='This is a pipeline smoke test and must not be used for scientific conclusions.'
    elif primary['ci_low']>0:
        verdict='In this independent test, normalization shows positive evidence relative to raw after tuning; the practical gain still needs to be judged together with the no-extra-closure-term baseline and the training-budget check.'
    elif primary['ci_high']<0:
        verdict='In this independent test, normalization relative to raw after tuning performs worse on average, with the paired interval entirely below zero.'
    else:
        verdict='In this independent test, there is not yet stable positive evidence that normalization improves on raw after tuning: the paired interval for the mean difference contains zero.'
    lines=['# Continuous Data Structure Recovery: Independent Validation of Normalization','',verdict,'',
        f"Main comparison (normalized − raw) directed AP: {primary['mean']:+.5f}, 95% paired-seed bootstrap interval [{primary['ci_low']:+.5f}, {primary['ci_high']:+.5f}].",
        f"Relative to the no-extra-closure-term baseline: {versus_base['mean']:+.5f}, interval [{versus_base['ci_low']:+.5f}, {versus_base['ci_high']:+.5f}].",'',
        'The statistics above are first averaged with equal weight across the two graph families and four strength levels for each test seed, then resampled over independent seeds. Hyperparameters were selected only on validation seeds; the intervals do not include tuning uncertainty.',
        '', '## Experimental design','',
        f"Fixed at 8 variables, {manifest['samples']} samples, independent N(0,1) noise, no variable deletion, no input standardization. The two graph families are a signed chain and a 12-edge sparse random DAG. Strengths are {manifest['strengths']}. Validation seeds {manifest['validation_seeds']}; test seeds {manifest['test_seeds']}. The same seed/graph family shares topology, base coefficients, noise, and shuffled column order across different strengths.",'',
        'All methods retain the DAGMA acyclicity term. The raw and normalized variants of the extra closure term differ only by gamma at matched weights. The data term mu is multiplied by 0.1 at each stage from an initial value of 10, with the closure term weight scaled by 0.1 in step; the initial closure weight candidates are 0.01, 0.1, 1, 10. Main budget is 30000 updates.',
        '', '## Configuration selected and locked on the validation set','', '|Graph family|Method|Initial closure weight|Validation AP|Validation selection threshold|','|---|---|---:|---:|---:|']
    for family in manifest['families']:
        for method in METHODS:
            cfg=selection[family][method]
            lines.append(f"|{family}|{method}|{cfg['alpha']}|{cfg['validation_ap']:.4f}|{cfg['threshold']}|")
    lines += ['', 'Weights were selected by validation directed AP for each graph family, averaged across the four strength levels; thresholds were selected by validation F1. The test set was not involved in selection. The no-extra-closure-term baseline is kept separately.',
        '', '## Independent test: mean directed AP','', '|Graph family|Strength|No extra closure term|raw|normalized|normalized − raw|95% paired interval (exploratory)|',
        '|---|---:|---:|---:|---:|---:|---|']
    for family in manifest['families']:
        for strength in manifest['strengths']:
            row={r['method']:r for r in summaries if r['family']==family and r['strength']==strength}
            p=next(r for r in cell_pairs if r['family']==family and r['strength']==strength and r['comparison']=='tuned_norm_minus_raw')
            lines.append(f"|{family}|{strength}|{row['bounded_wg']['directed_ap_mean']:.4f}|{row['closure_raw']['directed_ap_mean']:.4f}|{row['smnc']['directed_ap_mean']:.4f}|{p['mean']:+.4f}|[{p['ci_low']:+.4f}, {p['ci_high']:+.4f}]|")
    lines += ['', 'Per-condition intervals have not been corrected for multiple comparisons and are exploratory only. Full per-seed results, skeleton AP, F1, SHD, DAG fraction, and collapse counts are all saved in the CSVs.',
        '', '## Summary comparison (AP difference)','', '|Comparison|Mean difference|95% seed-paired interval|','|---|---:|---|']
    for r in overall:
        if r['metric']=='directed_ap_delta': lines.append(f"|{r['comparison']}|{r['mean']:+.5f}|[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]|")
    lines += ['', 'The anchor comparison fixes both methods\' initial closure weight at 0.1, and is used to separate performance at matched coefficients from performance after independent tuning. It is not another independent test.',
        '', '## Pre-specified check with extended training','', '|Graph family|Strength|Comparison|Mean difference at 30000 updates|Mean difference at 90000 updates|','|---|---:|---|---:|---:|']
    for r in budget_effects:
        lines.append(f"|{r['family']}|{r['strength']}|{r['comparison']}|{r['mean_delta_30000']:+.5f}|{r['mean_delta_90000']:+.5f}|")
    lines += ['', 'This check uses only the first two test seeds of each condition; it can reveal sensitivity to the training budget, but it does not prove convergence and does not substitute for the main 8-seed experiment.',
        '', '## Mathematical mechanism and bounds on the conclusion','',
        'The current closure term turns the final score u into softplus(u/c), where c=1 for raw and c=2^ceil(log2(d)) for normalized. The derivative with respect to u is sigmoid(u/c)/c. A very negative closure score can therefore receive a larger gradient, but this changes both penalty sensitivity and the optimization trajectory; it does not add information that is not already in the data.',
        'cycle_gradient_probe.csv and cycle_gradient_probe.png separately examine candidate cycles of different lengths. When the raw gradient for a long cycle is very small, normalization may improve numerical sensitivity; this mechanism by itself is not equivalent to better recovery of the true graph.',
        'Acyclicity alone cannot determine the true orientation among all valid DAGs. Here we use equal-variance independent Gaussian innovation noise to avoid the noise-variance changes introduced by the earlier round\'s variable deletion; orientation can still be hard to estimate with finite samples.',
        'A positive conclusion should jointly consider: whether it beats raw with independently tunable weights, whether it beats the no-extra-closure-term baseline, whether it is supported by skeleton/F1-type metrics, and whether it holds under a longer training budget. A positive mean in a single condition is not sufficient to support a general advantage.',
        'The results cover only the current implementation, an 8-node linear Gaussian model, two graph types, the given weight grid, and the given training budget. There are only 3 validation seeds and 8 test seeds; this is not a conclusion about all continuous, nonlinear, or large-graph settings.',
        '', '## Completeness check','',
        f"Number of fits: {len(validation)} validation, {len(tests)} test, {len(budget)} extended-budget; {len(failures)} recorded failures. All required test pairings succeeded; otherwise the analysis would have stopped rather than silently dropping seeds.",
        'Checked: tuning and test seeds are separated; the locked configuration was not changed; matched conditions share input hashes; fixed-weight raw/normalized differ only by gamma; the extended budget changes only the iteration count; the hashes of the original solver and data-evaluation code are unchanged.',
        'Raw data, estimated matrices, full trajectories, failure records, protocols, and code snapshots are all retained. All files are located within CausalClosure; no old files were deleted.']
    if trends:
        lines += ['', '## Weak-signal trend (exploratory)', '',
            'The slopes below represent the average change in the normalized − raw directed-AP difference each time edge strength is halved; a positive slope means the relative gain increases as the signal weakens. A slope does not imply the difference itself is positive. This analysis is exploratory and has not been corrected for multiple comparisons.',
            '', '|Scope|Comparison|Change in AP difference per halving|95% seed-paired interval|','|---|---|---:|---|']
        for r in trends:
            lines.append(f"|{r['scope']}|{r['comparison']}|{r['mean']:+.5f}|[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]|")
    lines += ['', '## Summary of skeleton and actual output graphs','',
        '|Method|Mean skeleton AP|Mean directed F1 (validation threshold)|Mean edgewise SHD|DAG fraction|Collapse count|',
        '|---|---:|---:|---:|---:|---:|']
    for method in METHODS:
        rr=[r for r in per_seed if r['method']==method]
        lines.append(f"|{method}|{np.mean([r['skeleton_ap'] for r in rr]):.4f}|{np.mean([r['directed_f1'] for r in rr]):.4f}|{np.mean([r['edgewise_shd'] for r in rr]):.3f}|{np.mean([r['dag'] for r in rr]):.3f}|{sum(r['collapsed'] for r in rr)}/{len(rr)}|")
    lines += ['', 'The above are equally weighted averages over all independent test conditions; SHD is counted as directed-edge edit distance, with reversed edges counted twice. Collapse is defined as the maximum absolute edge weight being below 1e-6. Both DAG fraction and F1 are computed at the threshold selected on the validation set for each method.',
        '', '## Figures','', '![Independent test directed AP](test_directed_ap.png)', '',
        '![Paired AP difference for normalization](paired_normalization_gain.png)', '',
        '![Validation-set weight sensitivity](validation_weight_sensitivity.png)', '',
        '![Gradient mechanism for candidate long cycles](cycle_gradient_probe.png)', '',
        'Error bars in the AP curves are standard deviations across test seeds; the difference plot shows paired bootstrap intervals. The last figure is an independent mechanism probe at 16 nodes in float64; the main fits use the original solver\'s default closure-computation precision.']
    (out/'analysis_report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    # Keep Markdown table rows contiguous while retaining readable prose paragraphs.
    text=(out/'analysis_report.md').read_text()
    text=text.replace('|\n\n|','|\n|')
    (out/'analysis_report.md').write_text(text,encoding='utf-8')
    verification=dict(selection_locked=True,sources_unchanged=True,paired_data_identical=True,
        test_seeds=manifest['test_seeds'],test_fits=len(tests),budget_fits=len(budget),failures=len(failures),
        analysis_sha256=sha(Path(__file__)),primary=primary,versus_baseline=versus_base)
    save_json(out/'verification.json',verification)
    (out/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    plot(out,manifest,selection,summaries,cell_pairs,validation)
    print('PRIMARY',primary,flush=True);print('VERSUS_BASELINE',versus_base,flush=True)
    print('BUDGET_EFFECTS',budget_effects,flush=True)
    print('REPORT',out/'analysis_report.md',flush=True)


def plot(out,manifest,selection,summaries,cell_pairs,validation):
    os.environ['MPLCONFIGDIR']=str(out/'runtime/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.titlesize':11})
    colors={'bounded_wg':'#707070','closure_raw':'#2876a8','smnc':'#df7529'}
    labels={'bounded_wg':'No extra closure','closure_raw':'Raw (validation tuned)','smnc':'Normalized (validation tuned)'}
    families=manifest['families'];strengths=sorted(manifest['strengths'])
    for metric,title,file in [('directed_ap','Directed edge AP','test_directed_ap.png'),
                              ('skeleton_ap','Skeleton AP','test_skeleton_ap.png'),
                              ('directed_f1','Directed F1 (validation threshold)','test_f1.png')]:
        fig,axes=plt.subplots(1,len(families),figsize=(5*len(families),4),squeeze=False)
        for ax,family in zip(axes[0],families):
            group=[r for r in summaries if r['family']==family]
            low=min(-.03,min(r[metric+'_mean']-r[metric+'_sd'] for r in group)-.03)
            high=max(1.03,max(r[metric+'_mean']+r[metric+'_sd'] for r in group)+.03)
            for method in METHODS:
                rr=sorted([r for r in group if r['method']==method],key=lambda r:r['strength'])
                ax.errorbar([r['strength'] for r in rr],[r[metric+'_mean'] for r in rr],
                    yerr=[r[metric+'_sd'] for r in rr],marker='o',capsize=3,color=colors[method],label=labels[method])
            ax.set_xscale('log',base=2);ax.set_xticks(strengths,[str(v) for v in strengths])
            ax.set(title=family,xlabel='Edge strength multiplier',ylim=(low,high))
            ax.axhline(1,color='gray',ls=':',lw=.7);ax.grid(alpha=.2);ax.legend(fontsize=8)
        axes[0,0].set_ylabel(title+'\nMean and SD across test seeds')
        fig.tight_layout();fig.savefig(out/file,dpi=180,bbox_inches="tight");plt.close(fig)
    fig,axes=plt.subplots(1,len(families),figsize=(5*len(families),4),squeeze=False)
    for ax,family in zip(axes[0],families):
        for comparison,color,label in [('tuned_norm_minus_raw','#df7529','Separately tuned weights'),
                                       ('anchor_norm_minus_raw','#707070','Same initial weight: 0.1')]:
            rr=sorted([r for r in cell_pairs if r['family']==family and r['comparison']==comparison],key=lambda r:r['strength'])
            yy=np.array([r['mean'] for r in rr]);lo=np.array([r['ci_low'] for r in rr]);hi=np.array([r['ci_high'] for r in rr])
            ax.errorbar([r['strength'] for r in rr],yy,yerr=np.array([np.maximum(yy-lo,0),np.maximum(hi-yy,0)]),
                        marker='o',capsize=3,color=color,label=label)
        ax.set_xscale('log',base=2);ax.set_xticks(strengths,[str(v) for v in strengths])
        ax.set(title=family,xlabel='Edge strength multiplier');ax.axhline(0,color='black',ls='--',lw=.8)
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0,0].set_ylabel('Normalized - raw directed AP\nExploratory 95% paired interval')
    fig.tight_layout();fig.savefig(out/'paired_normalization_gain.png',dpi=180,bbox_inches="tight");plt.close(fig)
    fig,axes=plt.subplots(1,len(families),figsize=(5*len(families),4),squeeze=False)
    for ax,family in zip(axes[0],families):
        for method in ('closure_raw','smnc'):
            values=[];errors=[]
            for alpha in manifest['positive_alpha_grid']:
                rr=[r for r in validation if r['family']==family and r['method']==method and r['alpha']==alpha and r['status']=='complete']
                seed_values=[np.mean([r['directed_ap'] for r in rr if r['seed']==seed]) for seed in manifest['validation_seeds']]
                value,error=mean_sd(seed_values);values.append(value);errors.append(error)
            ax.errorbar(manifest['positive_alpha_grid'],values,yerr=errors,marker='o',capsize=3,color=colors[method],label=method)
        baseline=np.mean([r['directed_ap'] for r in validation if r['family']==family and r['method']=='bounded_wg' and r['status']=='complete'])
        ax.axhline(baseline,color=colors['bounded_wg'],ls='--',label='No extra closure')
        ax.set_xscale('log');ax.set(title=family,xlabel='Initial closure weight (validation only)');ax.grid(alpha=.2);ax.legend()
    axes[0,0].set_ylabel('Validation directed AP\nPooled strengths; mean and seed SD')
    fig.tight_layout();fig.savefig(out/'validation_weight_sensitivity.png',dpi=180,bbox_inches="tight");plt.close(fig)
    with (out/'cycle_gradient_probe.csv').open() as stream: probe=list(csv.DictReader(stream))
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),sharey=True)
    for ax,gate in zip(axes,(.01,.1,.5)):
        for gamma,label,color in [(0.,'Raw','#2876a8'),(1.,'Normalized','#df7529')]:
            rr=sorted([r for r in probe if float(r['gate'])==gate and float(r['gamma'])==gamma],key=lambda r:int(r['cycle_length']))
            ax.plot([int(r['cycle_length']) for r in rr],[max(float(r['cycle_edge_gradient_norm']),1e-300) for r in rr],marker='o',label=label,color=color)
        ax.set_yscale('log');ax.set(title=f'Gate={gate}; 16-node probe',xlabel='Cycle length',xticks=[2,4,8,16]);ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel('Gradient norm on cycle edges (log scale)')
    fig.tight_layout();fig.savefig(out/'cycle_gradient_probe.png',dpi=180,bbox_inches="tight");plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to((ROOT/'results').resolve()):parser.error('Output must remain under CausalClosure/results')
    analyze(out)

if __name__=='__main__': main()
