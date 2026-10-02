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
    lines=['# 权重搜索边界检查','',
        '触发原因：查看独立测试分数之前，发现链图的 raw 和 normalized 都在原调参网格上界 10 取得最佳验证 AP。因此仅用原验证种子增加权重 100、1000。主实验的配置及结果继续单独保留。',
        '', '|方法|原选择权重|扩展后权重|扩展后验证 AP|','|---|---:|---:|---:|']
    for method in ('closure_raw','smnc'):
        cfg=new['chain'][method]
        lines.append(f"|{method}|{old['chain'][method]['alpha']}|{cfg['alpha']}|{cfg['validation_ap']:.5f}|")
    lines += ['',f"新增验证拟合 {state['validation']}；新增独立测试拟合 {state['test']}；记录失败 {state['failed']}。",
        '扩展选择是否仍在上界 1000：'+str(state['upper_boundary_selected'])+'。',
        '', '## 扩展选择后的链图测试结果','', '|强度|无额外闭包项 AP|raw AP|normalized AP|normalized F1（验证阈值）|','|---|---:|---:|---:|---:|']
    for strength in manifest['strengths']:
        rr={r['method']:r for r in summary if r['family']=='chain' and r['strength']==strength}
        lines.append(f"|{strength}|{rr['bounded_wg']['directed_ap_mean']:.4f}|{rr['closure_raw']['directed_ap_mean']:.4f}|{rr['smnc']['directed_ap_mean']:.4f}|{rr['smnc']['f1_mean']:.4f}|")
    lines += ['', '## 配对汇总','', '|范围|比较|AP 差值|95% 配对种子区间|','|---|---|---:|---|']
    for r in overall:
        if r['metric']=='directed_ap_delta':lines.append(f"|{r['scope']}|{r['comparison']}|{r['mean']:+.5f}|[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]|")
    lines += ['', 'all 对链图与原稀疏 DAG 的四档强度等权平均；chain 只汇总链图。区间以八个独立测试种子为重采样单位，条件于验证集选择，不包含调参不确定性。',
        '这是一项因验证网格边界触发的次级敏感性分析，不替换预先固定的主比较。没有使用测试表现挑选权重；若配置改变，仅新增相应拟合，其余数据与结果复用。',
        '扩展后 raw 权重的新配置另外完成四次 90000 更新检查，沿用预先指定的强度 0.4、0.1 和种子 200、201；详细配对结果见 extended_budget_comparison.csv。该检查只有两个种子，用于诊断优化预算敏感性。',
        '', '![扩展验证权重曲线](extended_validation_weights.png)']
    lines += ['', '## 扩展配置的长训练检查','', '|强度|比较|30000 更新 AP 差|90000 更新 AP 差|','|---|---|---:|---:|']
    for strength in (.4,.1):
        for comparison in ('norm_minus_raw','norm_minus_baseline'):
            rr=[r for r in budget_effects if r['strength']==strength and r['comparison']==comparison]
            lines.append(f"|{strength}|{comparison}|{np.mean([r['delta_30000'] for r in rr]):+.5f}|{np.mean([r['delta_90000'] for r in rr]):+.5f}|")
    text='\n\n'.join(lines).replace('|\n\n|','|\n|')+'\n'
    (out/'边界检查.md').write_text(text,encoding='utf-8')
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
    marker='## 补充：权重搜索边界检查'
    report=base/'分析报告.md';oldtext=report.read_text();oldtext=oldtext.split(marker)[0].rstrip()
    overall_ap=[r for r in overall if r['scope']=='all' and r['metric']=='directed_ap_delta']
    append=['',marker,'',f"链图的 raw 权重由 {old['chain']['closure_raw']['alpha']} 变为 {new['chain']['closure_raw']['alpha']}，normalized 由 {old['chain']['smnc']['alpha']} 变为 {new['chain']['smnc']['alpha']}。新增权重仅用验证集比较。"]
    for r in overall_ap:append.append(f"扩展选择后 {r['comparison']}：{r['mean']:+.5f}，95% 区间 [{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]。")
    append += ['',f"新增拟合 {state['validation']+state['test']+budget_state['budget']}（含四次扩展配置长训练），失败 {state['failed']+budget_state['failed']}；完整结果见同级 normalization_continuous_20260928_boundary/边界检查.md。",
        '该补充作为次级分析保留，原主比较仍完整保留。']
    report.write_text(oldtext+'\n\n'+'\n\n'.join(append)+'\n',encoding='utf-8')
    save_json(out/'verification.json',dict(shared_data=True,selection_hash_verified=True,source_hashes_verified=True,
        original_selection=old['chain'],expanded_selection=new['chain'],overall=overall,analysis_sha256=sha(Path(__file__))))
    (out/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    print('BOUNDARY_SELECTION',new['chain'],flush=True)
    print('EXPANDED_OVERALL',[r for r in overall if r['scope']=='all' and r['metric']=='directed_ap_delta'],flush=True)
    print('BOUNDARY_REPORT',out/'边界检查.md',flush=True)
if __name__=='__main__':main()
