"""Generate small, auditable summaries and the bundle to send back for analysis."""
import sys,tarfile,argparse
from pathlib import Path
sys.dont_write_bytecode=True
from engine import *

def stats(values):
    x=np.asarray(values,float);rng=np.random.default_rng(73801)
    boot=x[rng.integers(0,len(x),(10000,len(x)))].mean(axis=1)
    return dict(n=len(x),mean=float(x.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)))

def summarize(out):
    out=Path(out);manifest=read(out/'manifest.json');locked=read(out/'selection.json')
    assert locked['locked_before_test'];sel=locked['selection'];rows=read(out/'test_results.json')
    assert set(manifest['validation_seeds']).isdisjoint(manifest['test_seeds'])
    for p,digest in manifest['source_sha256'].items():assert sha(ROOT/p)==digest,('Source changed',p)
    if any(r['status']!='complete' for r in rows):raise RuntimeError('Selected test fit failed; no incomplete-case scientific average is produced. Read test_results.json.')
    flat=[];blocks=[];diagnostics=[];trace_cache={}
    for r in rows:
        t=sel[r['case']][r['arm']]['threshold'];m=threshold(r,t)
        flat.append(dict(case=r['case'],experiment=r['experiment'],seed=r['seed'],arm=r['arm'],alpha=r['alpha'],threshold=t,
            directed_ap=r['directed_ap'],skeleton_ap=r['skeleton_ap'],directed_f1=m['directed_f1'],f1_at_005=threshold(r,.05)['directed_f1'],
            edgewise_shd=m['edgewise_shd'],is_dag=m['is_dag'],collapsed=r['collapsed'],updates=r['total_updates'],seconds=r['seconds'],
            reused_baseline=r.get('reused_baseline',False),data_sha256=r['data_sha256'],checkpoint_sha256=r.get('checkpoint_sha256',''),
            branch_start_sha256=r.get('branch_start_sha256',''),target=r['target']))
        for b in r['blocks']:
            if b['threshold']==t:blocks.append(dict(case=r['case'],seed=r['seed'],arm=r['arm'],alpha=r['alpha'],**b))
        target=r['target']
        if target not in trace_cache:trace_cache[target]=read(Path(target)/'trace.json')['diagnostics']
        for d in trace_cache[target]:diagnostics.append(dict(case=r['case'],seed=r['seed'],arm=r['arm'],**d))
    csv_write(out/'selected_test.csv',flat);csv_write(out/'block_recovery.csv',blocks);csv_write(out/'gradient_diagnostics.csv',diagnostics)
    summary=[];pairs=[];lookup={(r['case'],r['seed'],r['arm']):r for r in flat}
    for case,cfgs in sel.items():
        for seed in manifest['test_seeds']:
            shared=[lookup[case,seed,a] for a in cfgs]
            assert len({r['data_sha256'] for r in shared})==1
            delayed=[r for r in shared if not r['arm'].endswith('_immediate')]
            assert len({r['checkpoint_sha256'] for r in delayed})==1
            assert len({r['branch_start_sha256'] for r in delayed})==1
        for arm,conf in cfgs.items():
            rr=[r for r in flat if r['case']==case and r['arm']==arm]
            summary.append(dict(case=case,arm=arm,alpha=conf['alpha'],threshold=conf['threshold'],seeds=len(rr),
                f1=float(np.mean([r['directed_f1'] for r in rr])),ap=float(np.mean([r['directed_ap'] for r in rr])),
                skeleton_ap=float(np.mean([r['skeleton_ap'] for r in rr])),shd=float(np.mean([r['edgewise_shd'] for r in rr])),
                dag_rate=float(np.mean([r['is_dag'] for r in rr])),collapsed=sum(r['collapsed'] for r in rr),upper_boundary=conf['upper_boundary']))
        contrasts=[('norm_warm','raw_warm'),('norm_warm','baseline')]
        contrasts+=([('norm_warm','norm_immediate'),('raw_warm','raw_immediate')] if case.startswith('warm_') else [('norm_warm','raw_matched_warm')])
        for left,right in contrasts:
            for seed in manifest['test_seeds']:
                a,b=lookup[case,seed,left],lookup[case,seed,right]
                pairs.append(dict(case=case,seed=seed,comparison=left+' - '+right,f1_delta=a['directed_f1']-b['directed_f1'],ap_delta=a['directed_ap']-b['directed_ap'],common_f1_delta=a['f1_at_005']-b['f1_at_005']))
    csv_write(out/'summary.csv',summary);csv_write(out/'paired_differences.csv',pairs)
    intervals=[]
    for case in sel:
        for comp in sorted({p['comparison'] for p in pairs if p['case']==case}):
            pp=[p for p in pairs if p['case']==case and p['comparison']==comp]
            for metric in ('f1_delta','ap_delta','common_f1_delta'):intervals.append(dict(scope=case,comparison=comp,metric=metric,**stats([p[metric] for p in pp])))
    for comp in ('norm_warm - raw_warm','norm_warm - baseline','norm_warm - norm_immediate'):
        for metric in ('f1_delta','ap_delta','common_f1_delta'):
            values=[np.mean([p[metric] for p in pairs if p['case'].startswith('warm_') and p['seed']==s and p['comparison']==comp]) for s in manifest['test_seeds']]
            intervals.append(dict(scope='warmup_macro',comparison=comp,metric=metric,**stats(values)))
    csv_write(out/'paired_intervals.csv',intervals)
    lines=['# Normalization follow-up results',
        'SMOKE TEST ONLY: not scientific evidence.' if manifest['smoke'] else 'Primary endpoint: warmup_macro normalized-warm minus raw-warm directed F1, using validation-selected thresholds.',
        'All selected test fits succeeded. Shared data and delayed-branch parameter hashes verified.',
        'The candidate-mask cycle experiment uses oracle structural information and is a mechanism diagnostic, not an unrestricted causal-discovery benchmark.',
        'Zero closure weight is allowed. raw_matched uses the normalized-selected alpha; only its threshold is separately selected. The matching ratio is detached and recalculated at the raw trajectory state.',
        'Intervals resample independent test seeds and condition on validation-selected settings; per-case intervals are exploratory and have no multiple-comparison adjustment.',
        'Reported updates include common-prefix updates and failed-retry updates. Immediate/delayed paths share the same nominal total budget. Delayed activation is half strength at stage 2 and full strength thereafter.',
        '|Case|Arm|Alpha|F1|AP|SHD|DAG rate|Collapsed|Upper grid boundary|',
        '|---|---|---:|---:|---:|---:|---:|---:|---|']
    for r in summary:lines.append(f"|{r['case']}|{r['arm']}|{r['alpha']:g}|{r['f1']:.4f}|{r['ap']:.4f}|{r['shd']:.2f}|{r['dag_rate']:.3f}|{r['collapsed']}/{r['seeds']}|{r['upper_boundary']}|")
    lines+=['','## Primary paired result']
    for r in intervals:
        if r['scope']=='warmup_macro' and r['comparison']=='norm_warm - raw_warm' and r['metric']=='f1_delta':lines.append(f"Mean F1 difference {r['mean']:+.5f}; paired 95% interval [{r['ci_low']:+.5f}, {r['ci_high']:+.5f}].")
    lines+=['','Upper-bound selections indicate an unresolved weight-search boundary, not an optimal hyperparameter. A zero-weight selection means validation preferred the baseline for that arm.','Send send_to_assistant.tar.gz after STATUS.json reports COMPLETE or COMPLETE_WITH_FAILURES. If FAILED/INTERRUPTED, send STATUS.json and the last 80 log lines.']
    (out/'REPORT.md').write_text('\n\n'.join(lines).replace('|\n\n|','|\n|')+'\n')
    dump(out/'verification.json',dict(shared_data=True,common_parameter_checkpoints=True,source_hashes=True,validation_test_disjoint=True,selection_sha256=sha(out/'selection.json'),selected_test_rows=len(rows)))

def bundle(out):
    out=Path(out);files=['STATUS.json','manifest.json','selection.json','fit_counts.json','failures.json','summary.csv','selected_test.csv','block_recovery.csv','gradient_diagnostics.csv','gradient_probe.csv','paired_differences.csv','paired_intervals.csv','validation_grid.csv','verification.json','REPORT.md']
    temp=out/'send_to_assistant.tar.gz.tmp'
    with tarfile.open(temp,'w:gz') as tf:
        for name in files:
            p=out/name
            if p.exists():tf.add(p,arcname=name)
        tf.add(out/'source',arcname='source')
    temp.replace(out/'send_to_assistant.tar.gz')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'results'):p.error('Output must be under CausalClosure/results')
    summarize(out);bundle(out);print('SUMMARIZED',out)
