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
    if manifest['smoke']: verdict='这是流程试运行，不能用于科学结论。'
    elif primary['ci_low']>0:
        verdict='在本次独立测试中，归一化相对调参后的 raw 显示正向证据；仍需结合无额外闭包项基线及训练预算检查判断实用收益。'
    elif primary['ci_high']<0:
        verdict='在本次独立测试中，归一化相对调参后的 raw 平均表现较差，配对区间整体低于零。'
    else:
        verdict='在本次独立测试中，归一化相对调参后的 raw 尚无稳定正向证据：平均差值的配对区间包含零。'
    lines=['# 连续数据结构恢复：Normalization 独立验证','',verdict,'',
        f"主比较（normalized − raw）有向 AP：{primary['mean']:+.5f}，95% 配对种子 bootstrap 区间 [{primary['ci_low']:+.5f}, {primary['ci_high']:+.5f}]。",
        f"相对无额外闭包项基线：{versus_base['mean']:+.5f}，区间 [{versus_base['ci_low']:+.5f}, {versus_base['ci_high']:+.5f}]。",'',
        '上述统计先对每个测试种子的两种图族、四档强度等权平均，再对独立种子重采样。超参数只在验证种子上选择；区间未包含调参不确定性。',
        '', '## 实验设计','',
        f"固定 8 个变量，{manifest['samples']} 个样本，独立 N(0,1) 噪声，无删变量、无输入标准化。两种图族为带符号的链和 12 边稀疏随机 DAG。强度为 {manifest['strengths']}。验证种子 {manifest['validation_seeds']}；测试种子 {manifest['test_seeds']}。同种子/图族在不同强度下共享拓扑、基础系数、噪声和打乱的列顺序。",'',
        '所有方法保留 DAGMA 无环项。额外闭包项的 raw 与 normalized 在相同权重时只差 gamma。数据项 mu 从 10 逐阶段乘 0.1，闭包项权重也同步乘 0.1；初始闭包权重候选为 0.01、0.1、1、10。主预算 30000 更新。',
        '', '## 验证集选择并锁定的配置','', '|图族|方法|闭包初始权重|验证 AP|验证选择阈值|','|---|---|---:|---:|---:|']
    for family in manifest['families']:
        for method in METHODS:
            cfg=selection[family][method]
            lines.append(f"|{family}|{method}|{cfg['alpha']}|{cfg['validation_ap']:.4f}|{cfg['threshold']}|")
    lines += ['', '权重按每个图族跨四档强度的验证有向 AP 选择；阈值按验证 F1 选择。测试集未参与选择。无额外闭包项基线单独保留。',
        '', '## 独立测试：平均有向 AP','', '|图族|强度|无额外闭包项|raw|normalized|normalized − raw|95% 配对区间（探索性）|',
        '|---|---:|---:|---:|---:|---:|---|']
    for family in manifest['families']:
        for strength in manifest['strengths']:
            row={r['method']:r for r in summaries if r['family']==family and r['strength']==strength}
            p=next(r for r in cell_pairs if r['family']==family and r['strength']==strength and r['comparison']=='tuned_norm_minus_raw')
            lines.append(f"|{family}|{strength}|{row['bounded_wg']['directed_ap_mean']:.4f}|{row['closure_raw']['directed_ap_mean']:.4f}|{row['smnc']['directed_ap_mean']:.4f}|{p['mean']:+.4f}|[{p['ci_low']:+.4f}, {p['ci_high']:+.4f}]|")
    lines += ['', '逐条件区间未作多重比较校正，只作探索性分析。完整逐种子结果、骨架 AP、F1、SHD、DAG 比例和塌缩次数均保存在 CSV。',
        '', '## 汇总对照（AP 差值）','', '|比较|平均差值|95% 种子配对区间|','|---|---:|---|']
    for r in overall:
        if r['metric']=='directed_ap_delta': lines.append(f"|{r['comparison']}|{r['mean']:+.5f}|[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]|")
    lines += ['', 'anchor 对照固定两者初始闭包权重均为 0.1，用于区分相同系数下的表现与独立调参后的表现。它不是另一次独立测试。',
        '', '## 延长训练的预先指定检查','', '|图族|强度|比较|30000 更新平均差值|90000 更新平均差值|','|---|---:|---|---:|---:|']
    for r in budget_effects:
        lines.append(f"|{r['family']}|{r['strength']}|{r['comparison']}|{r['mean_delta_30000']:+.5f}|{r['mean_delta_90000']:+.5f}|")
    lines += ['', '本检查只用每个条件的前两个测试种子；可揭示训练预算敏感性，不能证明已收敛，也不能替代 8 种子主实验。',
        '', '## 数学机制与结论边界','',
        '当前闭包项将最终分数 u 变成 softplus(u/c)，其中 raw 的 c=1，normalized 的 c=2^ceil(log2(d))。对 u 的导数为 sigmoid(u/c)/c。很负的闭包分数可能因此获得更大的梯度，但这既改变惩罚灵敏度，也改变优化过程；它不增加数据中的信息。',
        'cycle_gradient_probe.csv 和 cycle_gradient_probe.png 单独检验不同长度的候选环。当长环的原始梯度很小时，归一化可能改善数值灵敏度；这种机制本身不等价于真实图恢复更好。',
        '无环性本身不能在所有合法 DAG 之间确定真实方向。这里使用等方差独立高斯创新噪声，避免前一轮删点引入的噪声方差变化；有限样本下方向仍可能难以估计。',
        '正向结论应同时关注：是否胜过可独立调权重的 raw、是否胜过无额外闭包项基线、是否有骨架/F1等指标支持，以及长预算下是否保持。单个条件的正向均值不足以支持普遍优势。',
        '结果仅覆盖当前实现、8 节点线性高斯模型、两类图、给定权重网格与训练预算。验证种子只有 3 个，测试种子只有 8 个；这不是对所有连续、非线性或大图情形的结论。',
        '', '## 完整性核验','',
        f"拟合数量：验证 {len(validation)}，测试 {len(tests)}，长预算 {len(budget)}；记录失败 {len(failures)}。所有必需的测试配对均成功，否则分析会停止，不会静默丢弃种子。",
        '已核对：调参与测试种子分离；锁定配置未改变；相同条件共享输入哈希；固定权重 raw/normalized 只差 gamma；长预算只改变迭代数；原求解器和数据评价代码的哈希未改变。',
        '原始数据、估计矩阵、完整轨迹、失败记录、协议与代码快照均保留。所有文件位于 CausalClosure；没有删除旧文件。']
    if trends:
        lines += ['', '## 弱信号趋势（探索性）', '',
            '以下斜率表示边强度每减半时，normalized − raw 有向 AP 差值的平均变化；正斜率表示相对收益随信号减弱而增加。斜率并不意味着差值本身为正。本分析属于探索性分析，未作多重比较校正。',
            '', '|范围|比较|每减半一次的 AP 差值变化|95% 配对种子区间|','|---|---|---:|---|']
        for r in trends:
            lines.append(f"|{r['scope']}|{r['comparison']}|{r['mean']:+.5f}|[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]|")
    lines += ['', '## 骨架与实际输出图的汇总','',
        '|方法|平均骨架 AP|平均有向 F1（验证阈值）|平均 edgewise SHD|DAG 比例|塌缩次数|',
        '|---|---:|---:|---:|---:|---:|']
    for method in METHODS:
        rr=[r for r in per_seed if r['method']==method]
        lines.append(f"|{method}|{np.mean([r['skeleton_ap'] for r in rr]):.4f}|{np.mean([r['directed_f1'] for r in rr]):.4f}|{np.mean([r['edgewise_shd'] for r in rr]):.3f}|{np.mean([r['dag'] for r in rr]):.3f}|{sum(r['collapsed'] for r in rr)}/{len(rr)}|")
    lines += ['', '以上对所有独立测试条件等权平均；SHD 按有向边编辑计数，反向边计两次。塌缩定义为最大绝对边权小于 1e-6。DAG 比例与 F1 均按各方法在验证集选定的阈值计算。',
        '', '## 图表','', '![独立测试有向 AP](test_directed_ap.png)', '',
        '![归一化的配对 AP 差值](paired_normalization_gain.png)', '',
        '![验证集权重敏感性](validation_weight_sensitivity.png)', '',
        '![候选长环的梯度机制](cycle_gradient_probe.png)', '',
        'AP 曲线误差条为跨测试种子的标准差；差值图为配对 bootstrap 区间。最后一图是 16 节点、float64 的独立机制探针；主拟合使用原求解器默认的闭包计算精度。']
    (out/'分析报告.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    # Keep Markdown table rows contiguous while retaining readable prose paragraphs.
    text=(out/'分析报告.md').read_text()
    text=text.replace('|\n\n|','|\n|')
    (out/'分析报告.md').write_text(text,encoding='utf-8')
    verification=dict(selection_locked=True,sources_unchanged=True,paired_data_identical=True,
        test_seeds=manifest['test_seeds'],test_fits=len(tests),budget_fits=len(budget),failures=len(failures),
        analysis_sha256=sha(Path(__file__)),primary=primary,versus_baseline=versus_base)
    save_json(out/'verification.json',verification)
    (out/'source'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    plot(out,manifest,selection,summaries,cell_pairs,validation)
    print('PRIMARY',primary,flush=True);print('VERSUS_BASELINE',versus_base,flush=True)
    print('BUDGET_EFFECTS',budget_effects,flush=True)
    print('REPORT',out/'分析报告.md',flush=True)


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
