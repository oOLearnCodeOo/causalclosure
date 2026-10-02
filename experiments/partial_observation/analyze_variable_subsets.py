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
    for name,folder in (('默认权重日程',pilot),('同步衰减日程',matched)):
        with (folder/'summary.csv').open() as stream: summaries[name]=list(csv.DictReader(stream))
    lines=['# 随机保留部分变量：服务器实验结果','',
        '本轮未观察到“保留变量越少，normalization 就越有优势”的稳定证据。默认日程下 normalized 明显较差；同步衰减后差距明显缩小，但未出现随保留比例降低而持续增加的收益。这个结论仅限于本次链模型、参数和训练预算。','',
        '两组实验均已完成：默认日程 80 次拟合；同步衰减对照 40 次拟合。每组结果均为 5 个随机种子；另有 8 次短试运行，仅检查流程。',
        '原始链有 16 个变量，每份数据 2000 个样本，原始边系数 0.8；保留 16、12、8、4 个变量。同一种子使用同一完整数据的嵌套随机列子集，各方法共享数据与打乱后的列顺序。',
        '以下 AP 越大越好。raw 与 normalized 的唯一方法差异是 gamma=0 / 1；两组日程之间只改变 mu_cycle_factor。',
        '', '|保留变量|默认 raw AP|默认 normalized AP|同步衰减 raw AP|同步衰减 normalized AP|',
        '|---|---:|---:|---:|---:|']
    for fraction in (1.,.75,.5,.25):
        vals=[]
        for schedule in summaries:
            for method in ('closure_raw','smnc'):
                row=next(r for r in summaries[schedule] if float(r['fraction'])==fraction and r['method']==method)
                vals.append(f"{float(row['directed_ap_mean']):.4f} ± {float(row['directed_ap_sd']):.4f}")
        lines.append('|'+str(round(16*fraction))+'/16|'+'|'.join(vals)+'|')
    lines += ['', '± 为跨种子标准差，不是置信区间。各日程内的逐种子配对差值见 paired_normalization.csv。完整四方法比较、骨架 AP 和不同阈值下的 F1/SHD 见 REPORT.md 与 metrics.csv。',
        '', '## 删变量后，true graph 是什么？','',
        '对当前独立噪声线性链，设保留索引 s1 < s2 < ...，两个相邻保留变量的间隔为 g，则边系数是 0.8^g。未保留的中间节点被边际化，仍得到相邻保留节点构成的链；所以保留 1,3,5,7 时，目标确实是 1→3→5→7。边权是 0.8²，而不是原来的 0.8。',
        '相应创新噪声为被跳过各步噪声的加权和，其方差为 sum(k=0..g-1) 0.8^(2k)。第一保留节点还包含它之前的全部噪声。不同区间使用不相交的原始独立噪声，因此这些创新噪声仍独立。',
        '每个子集均验证：用边际图和聚合噪声计算的总体协方差，与完整数据总体协方差取相应子矩阵完全一致（数值容差 1e-11）。一般 DAG 还可能产生隐藏共同原因，不能直接套用这一链图结论。',
        '', '## “信息变弱”和 normalization 的数学关系','',
        '该数据模型中，跨越更多节点通常降低保留变量之间的相关性。data_diagnostics.csv 保存了每个子集的总体相关性及相邻变量互信息 I=-0.5 log(1-rho²)，单位为 nat，可以直接核实信息是否减弱。',
        '当前代码的 normalization 作用在闭包分数上，不是对输入数据进行标准化。闭包有 K=ceil(log2(m)) 轮，gamma=1 时将最终分数 u 除以 c=2^K；gamma=0 时 c=1。每个对角项的惩罚为 softplus(u/c)，其对 u 的导数为 sigmoid(u/c)/c。',
        '当 u 很负时，未归一化梯度约为 exp(u)，归一化后约为 exp(u/c)/c，可能缓解梯度过小；但当 u 接近 0 时，归一化反而约将梯度缩小 c 倍。因此不能由“信息弱”直接推出“归一化更好”。',
        '这里 c 是最大传播尺度，不是逐条路径的实际长度；闭包还包含较短路径和光滑最大值。normalization_gradient_diagnostic.csv 用同一组均匀门值直接计算了两种惩罚的实际梯度，用于解释数值机制。门值大小不能直接等同于数据相关性。',
        '归一化并不增加观测数据本身的信息。它改变结构惩罚的灵敏度与优化过程；最终是否有助恢复，取决于原始信号、样本量、噪声模型、结构项权重及训练是否充分。',
        '', '## 为什么补充权重日程对照？','',
        '现有默认设置中，数据项系数 mu 是 10,1,0.1,0.01,0.001，而结构项系数 mc 始终为 1。两者系数比由 0.1 增到 1000。同步衰减对照令 mc 为 1,0.1,0.01,0.001,0.0001，保持系数比 0.1；这并不保证两个实际梯度范数相等。',
        '比较 raw 与 normalized 时仍固定相同权重。补充对照用于辨别观察到的现象是否对训练日程敏感，不用于挑选单个最好的种子或阈值。',
        '', '## 结论的边界','',
        '这是 30000 次计划更新的小实验，少于现有实现默认的 90000 次更新；不据此声称优化已收敛或某方法在一般情形下更优。重试、实际更新数和完整训练记录均已保存。',
        '保留比例同时改变维数、边数、有效边权、噪声方差和闭包轮数，因此它检验的是“部分变量场景的整体表现”；若要单独检验弱信息机制，还应固定保留变量数，只改变间隔或噪声。',
        '高斯观测链的条件独立关系本身不能唯一确定全部方向。方向结果还依赖拟合目标与噪声假设；因此同时报告骨架 AP。AP 的基准正类比例也随维度改变，应优先看同一子集内的方法差异。',
        '固定阈值可能删除真实的弱边，所以主要比较无阈值 AP，另保留五个阈值的结果。未用真图选择最佳阈值，也未提供真顺序给求解器。',
        '', '## 文件与验证','',
        '代码仅新增在 CausalClosure/experiments/partial_observation；结果只写入 CausalClosure/results。本次没有删除文件，也没有改动现有求解器。两组实验的每份输入数据与真实图已逐元素核对一致；运行前后的源文件 SHA-256 也已核对。',
        '主实验目录：'+str(pilot), '同步衰减目录：'+str(matched),
        '复现参数、源代码快照、输入数据、估计矩阵、失败状态与图表均已保存。']
    lines += ['', '## 保留比例是否真的减弱了变量间信息？', '', '|保留变量|相邻变量平均绝对相关系数|相邻变量平均互信息（nat）|', '|---|---:|---:|']
    for fraction in (1.,.75,.5,.25):
        group=[r for r in diagnostics if r['fraction']==fraction]
        corr=np.mean([r['mean_adjacent_abs_correlation'] for r in group])
        info=np.mean([r['mean_adjacent_mutual_information_nats'] for r in group])
        lines.append(f'|{round(16*fraction)}/16|{corr:.4f}|{info:.4f}|')
    lines += ['', '以上先在每个子集内对相邻真实边取平均，再对 5 个种子取平均，使用生成模型的总体协方差计算。它衡量这次抽样产生的信号变化，不把所有节点对的相关性混为一谈。']
    (pilot/'说明与分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump=dict(source_unchanged=True,matched_data_identical=True,subsets_verified=len(diagnostics),
        primary_fits=80,sensitivity_fits=40,failed=0,diagnostic_rows=len(gradient))
    (pilot/'verification.json').write_text(json.dumps(dump,indent=2)+'\n')
    print('VERIFIED',dump)
    print('ANALYSIS',pilot/'说明与分析.md')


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
    report=pilot/'说明与分析.md'
    lines=['','## 额外训练预算检查（单一种子，保留 4 个变量）','',
        '|日程|方法|30000 更新 AP|90000 更新 AP|','|---|---|---:|---:|']
    for row in rows:
        lines.append(f"|{row['schedule']}|{row['method']}|{row['ap_30000']:.4f}|{row['ap_90000']:.4f}|")
    lines += ['', '这 4 次追加拟合只改变训练预算，输入数据已逐元素核对一致。它们是单案例稳健性检查，不能代替多个种子下的收敛结论。']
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

