#!/usr/bin/env python
"""Report validation-only boundary expansion as a separate sensitivity analysis."""
import os,sys,json,csv
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).parent))
from analyze_study import ROOT,read,sha,save_json,save_csv,paired_stats,threshold_record,record_key
import numpy as np

def main():
    base=ROOT/'results/normalization_continuous_20260928_v1'
    out=ROOT/'results/normalization_continuous_20260928_boundary'
    state=read(out/'STATUS.json');assert state['status'] in ('complete','complete_with_failures')
    assert read(base/'STATUS.json')['status'] in ('complete','complete_with_failures')
    manifest=read(base/'manifest.json');extra_manifest=read(out/'manifest.json')
    for name,value in extra_manifest['source_sha256'].items(): assert sha(Path(__file__).with_name(name))==value
    locked=read(out/'selection.json');assert locked['locked_before_additional_test']
    assert sha(out/'selection.json')==state['selection_sha256']
    old=read(base/'selection.json')['selection'];new=dict(old);new['chain']=locked['selection']['chain']
    lookup={record_key(r):r for r in read(base/'test_results.json')+read(out/'test_results.json')}
    pairs=[];summary=[]
    for family in manifest['families']:
        for strength in manifest['strengths']:
            collected={m:[] for m in ('bounded_wg','closure_raw','smnc')}
            for seed in manifest['test_seeds']:
                selected={m:lookup[family,strength,seed,m,new[family][m]['alpha']] for m in collected}
                assert all(r['status']=='complete' for r in selected.values())
                assert len({r['data_sha256'] for r in selected.values()})==1
                for method,row in selected.items():collected[method].append(row)
                for comparison,right in [('norm_minus_raw','closure_raw'),('norm_minus_baseline','bounded_wg')]:
                    l,r=selected['smnc'],selected[right]
                    lt=threshold_record(l,new[family]['smnc']['threshold']);rt=threshold_record(r,new[family][right]['threshold'])
                    pairs.append(dict(family=family,strength=strength,seed=seed,comparison=comparison,
                        directed_ap_delta=l['directed_ap']-r['directed_ap'],skeleton_ap_delta=l['skeleton_ap']-r['skeleton_ap'],
                        validation_threshold_f1_delta=lt['directed_f1']-rt['directed_f1']))
            for method,rows in collected.items():
                summary.append(dict(family=family,strength=strength,method=method,alpha=new[family][method]['alpha'],
                    directed_ap_mean=float(np.mean([r['directed_ap'] for r in rows])),
                    skeleton_ap_mean=float(np.mean([r['skeleton_ap'] for r in rows])),
                    f1_mean=float(np.mean([threshold_record(r,new[family][method]['threshold'])['directed_f1'] for r in rows])),
                    collapsed=sum(r['collapsed'] for r in rows)))
    overall=[]
    for scope in ('all','chain'):
        for comparison in ('norm_minus_raw','norm_minus_baseline'):
            for metric in ('directed_ap_delta','skeleton_ap_delta','validation_threshold_f1_delta'):
                values=[np.mean([r[metric] for r in pairs if r['seed']==seed and r['comparison']==comparison and (scope=='all' or r['family']==scope)]) for seed in manifest['test_seeds']]
                overall.append(dict(scope=scope,comparison=comparison,metric=metric,**paired_stats(values)))
    save_csv(out/'extended_test_summary.csv',summary);save_csv(out/'extended_test_paired.csv',pairs);save_csv(out/'extended_overall_summary.csv',overall)
    budget_out=ROOT/'results/normalization_continuous_20260928_boundary_budget'
    budget_state=read(budget_out/'STATUS.json');assert budget_state['status']=='complete' and budget_state['failed']==0
    budget_manifest=read(budget_out/'manifest.json')
    assert sha(Path(__file__).with_name('run_boundary_budget.py'))==budget_manifest['source_sha256']
    assert sha(out/'selection.json')==budget_manifest['boundary_selection_sha256']
    budget_lookup={record_key(r):r for r in read(base/'budget_results.json')+read(budget_out/'budget_results.json')}
    budget_rows=[];budget_effects=[]
    for strength in (.4,.1):
        for seed in (200,201):
            selected_short={};selected_long={}
            for method in ('bounded_wg','closure_raw','smnc'):
                key=('chain',strength,seed,method,new['chain'][method]['alpha'])
                short=lookup[key];long=budget_lookup[key]
                assert short['status']==long['status']=='complete'
                assert short['data_sha256']==long['data_sha256']
                c0=dict(short['config']);c1=dict(long['config'])
                assert c0.pop('warm_iter')==5000 and c1.pop('warm_iter')==20000
                assert c0==c1
                selected_short[method]=short;selected_long[method]=long
                budget_rows.append(dict(strength=strength,seed=seed,method=method,alpha=key[-1],ap_30000=short['directed_ap'],ap_90000=long['directed_ap'],updates_30000=short['updates'],updates_90000=long['updates']))
            for comparison,right in [('norm_minus_raw','closure_raw'),('norm_minus_baseline','bounded_wg')]:
                budget_effects.append(dict(strength=strength,seed=seed,comparison=comparison,delta_30000=selected_short['smnc']['directed_ap']-selected_short[right]['directed_ap'],delta_90000=selected_long['smnc']['directed_ap']-selected_long[right]['directed_ap']))
    save_csv(out/'extended_budget_comparison.csv',budget_rows)
    save_csv(out/'extended_budget_paired_effects.csv',budget_effects)
    lines=['# Weight-Search Boundary Check','',
        'Trigger: before looking at the independent test scores, we found that both raw and normalized for the chain graph achieved their best validation AP at the upper bound of the original tuning grid, 10. So we added weights 100 and 1000 using only the original validation seeds. The main experiment\'s configuration and results remain separately preserved.',
        '', '|Method|Originally selected weight|Weight after extension|Validation AP after extension|','|---|---:|---:|---:|']
    for method in ('closure_raw','smnc'):
        cfg=new['chain'][method]
        lines.append(f"|{method}|{old['chain'][method]['alpha']}|{cfg['alpha']}|{cfg['validation_ap']:.5f}|")
    lines += ['',f"{state['validation']} new validation fits added; {state['test']} new independent-test fits added; {state['failed']} recorded failures.",
        'Is the extended selection still at the upper bound of 1000: '+str(state['upper_boundary_selected'])+'.',
        '', '## Chain-graph test results after extended selection','', '|Strength|No extra closure term AP|raw AP|normalized AP|normalized F1 (validation threshold)|','|---|---:|---:|---:|---:|']
    for strength in manifest['strengths']:
        rr={r['method']:r for r in summary if r['family']=='chain' and r['strength']==strength}
        lines.append(f"|{strength}|{rr['bounded_wg']['directed_ap_mean']:.4f}|{rr['closure_raw']['directed_ap_mean']:.4f}|{rr['smnc']['directed_ap_mean']:.4f}|{rr['smnc']['f1_mean']:.4f}|")
    lines += ['', '## Paired summary','', '|Scope|Comparison|AP difference|95% seed-paired interval|','|---|---|---:|---|']
    for r in overall:
        if r['metric']=='directed_ap_delta':lines.append(f"|{r['scope']}|{r['comparison']}|{r['mean']:+.5f}|[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]|")
    lines += ['', '"all" is the equal-weight average over the four strength levels for both the chain graph and the original sparse DAG; "chain" aggregates only the chain graph. Intervals resample over the eight independent test seeds, are conditioned on the validation-set selection, and do not include tuning uncertainty.',
        'This is a secondary sensitivity analysis triggered by hitting the validation grid boundary, and it does not replace the pre-specified main comparison. Test performance was not used to pick weights; if the configuration changes, only the corresponding additional fits are run, and the rest of the data and results are reused.',
        'For the new configuration with the extended raw weight, four additional 90000-update checks were run, following the pre-specified strengths of 0.4 and 0.1 and seeds 200 and 201; see extended_budget_comparison.csv for the detailed paired results. This check uses only two seeds and is meant to diagnose sensitivity to the optimization budget.',
        '', '![Extended validation weight curve](extended_validation_weights.png)']
    lines += ['', '## Extended-configuration long-training check','', '|Strength|Comparison|AP difference at 30000 updates|AP difference at 90000 updates|','|---|---|---:|---:|']
    for strength in (.4,.1):
        for comparison in ('norm_minus_raw','norm_minus_baseline'):
            rr=[r for r in budget_effects if r['strength']==strength and r['comparison']==comparison]
            lines.append(f"|{strength}|{comparison}|{np.mean([r['delta_30000'] for r in rr]):+.5f}|{np.mean([r['delta_90000'] for r in rr]):+.5f}|")
    text='\n\n'.join(lines).replace('|\n\n|','|\n|')+'\n'
    (out/'boundary_check.md').write_text(text,encoding='utf-8')
    os.environ['MPLCONFIGDIR']=str(out/'runtime/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    grid=locked['validation_grid']
    for method,color in [('closure_raw','#2876a8'),('smnc','#df7529')]:
        rr=sorted([r for r in grid if r['method']==method and r['eligible']],key=lambda r:r['alpha'])
        ax.plot([r['alpha'] for r in rr],[r['mean_validation_ap'] for r in rr],marker='o',label=method,color=color)
    baseline=next(r['mean_validation_ap'] for r in grid if r['method']=='bounded_wg')
    ax.axhline(baseline,color='gray',ls='--',label='No extra closure');ax.set_xscale('log')
    ax.set(xlabel='Initial closure weight (validation data only)',ylabel='Mean validation directed AP',title='Chain: expanded validation weight range')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(out/'extended_validation_weights.png',dpi=180);plt.close(fig)
    marker='## Supplement: weight-search boundary check'
    report=base/'analysis_report.md';oldtext=report.read_text();oldtext=oldtext.split(marker)[0].rstrip()
    overall_ap=[r for r in overall if r['scope']=='all' and r['metric']=='directed_ap_delta']
    append=['',marker,'',f"For the chain graph, the raw weight range was extended from {old['chain']['closure_raw']['alpha']} to {new['chain']['closure_raw']['alpha']}, and normalized from {old['chain']['smnc']['alpha']} to {new['chain']['smnc']['alpha']}. The new weights are used only for validation-set comparison."]
    for r in overall_ap:append.append(f"{r['comparison']} after extended selection: {r['mean']:+.5f}, 95% interval [{r['ci_low']:+.5f}, {r['ci_high']:+.5f}].")
    append += ['',f"{state['validation']+state['test']+budget_state['budget']} new fits were added (including four extended-configuration long-training runs), {state['failed']+budget_state['failed']} failures; full results are in the sibling directory normalization_continuous_20260928_boundary/boundary_check.md.",
        'This supplement is kept as a secondary analysis; the original main comparison remains fully intact.']
    report.write_text(oldtext+'\n\n'+'\n\n'.join(append)+'\n',encoding='utf-8')
    save_json(out/'verification.json',dict(shared_data=True,selection_hash_verified=True,source_hashes_verified=True,
        original_selection=old['chain'],expanded_selection=new['chain'],overall=overall,analysis_sha256=sha(Path(__file__))))
    (out/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print('BOUNDARY_SELECTION',new['chain'],flush=True)
    print('EXPANDED_OVERALL',[r for r in overall if r['scope']=='all' and r['metric']=='directed_ap_delta'],flush=True)
    print('BOUNDARY_REPORT',out/'boundary_check.md',flush=True)
if __name__=='__main__':main()
