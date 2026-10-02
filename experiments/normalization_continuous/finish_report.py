from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/normalization_continuous_20260928_v1'
NOTE="## 如何理解这些结果\n\n本轮结论是：当前实现的 normalization 有明确的数值梯度作用，但在这组连续数据恢复实验中，没有表现出稳定的整体恢复收益，也没有证据支持“信号越弱，收益越大”。这与“normalization 在所有问题上都无效”不同。\n\n### 1. 先固定变量数，单独控制信号\n\n这次主实验固定 8 个观测变量和 2000 个样本，只降低结构系数，避免抽取变量同时改变图的维度、路径长度和噪声模型。链图与稀疏 DAG 都有三种对照：无额外闭包项、raw 闭包、normalized 闭包。三者均保留同一个 DAGMA 骨干和无环约束。\n\n“Normalization”在这里特指闭包读出除以尺度长度；不是把输入数据标准化。每个图族、每种方法各自从验证集选择一个权重，并跨四档信号共用。这个设计检验的是同一配置对信号变化的稳健性，并没有穷尽针对每档信号单独调参的所有可能。\n\n### 2. 主比较与补充检查一致地缺少稳定正向证据\n\n主比较 normalized − raw 的有向 AP 为 −0.00398，95% 配对种子 bootstrap 区间为 [−0.02196, +0.01254]。相对无额外闭包项基线为 −0.00941，区间 [−0.03034, +0.00833]。八个种子的区间条件于验证集选出的配置，不包括调参不确定性。\n\n把 raw/normalized 的权重同时固定为 0.1，AP 差值为 +0.00053，区间 [−0.00949, +0.00891]。因验证网格边界触发的扩展检查把链图 raw 的权重从 10 改为 1000；扩展后整体差值为 +0.00465，区间 [−0.01828, +0.02503]，仍未显示稳定收益。raw 的最佳验证权重仍在扩展网格上界，不能声称已找到全局最优权重。\n\n稀疏 DAG 在强度 0.4 时有局部改善：基线和 raw 的 AP 均为 0.8948，normalized 为 0.9112。但在强度 0.1 时 normalized 为 0.5906，低于基线 0.5988。预先指定的两个种子长训练检查中，这一弱信号条件下 normalized − raw 从 +0.0742 变成 −0.0127。因此局部增益也不能直接视为训练预算无关的优势。\n\n### 3. 不能只看 AP：极小的边权仍能被排序\n\n链图强度 0.1 时，主配置 normalized 的 8/8 次测试全部塌缩，最大绝对边权只有约 6.5e−20 至 2.2e−19。它的 AP 仍为 0.4175，因为 AP 只评价相对排序；但验证选定阈值下 F1 为 0，所有测试阈值 0.01–0.2 下也都是空图。对应基线和 raw 的 F1 均约 0.5213。\n\n所有条件平均，基线/raw/normalized 的验证阈值 F1 分别为 0.7805/0.7764/0.7109。共同阈值 0.05 下 normalized 也更差，因此该现象不能仅归因于不同方法使用不同阈值。空图本身满足无环条件，DAG 比例提高也不能单独证明恢复更好。\n\n骨架 AP 大部分接近 1，而有向 AP 在弱链图上明显下降，提示方向恢复是重要困难。不能把它笼统归咎于“高斯模型不可辨识”：本轮使用独立等方差高斯噪声，满足额外的可辨识性条件；有限样本和优化误差仍会影响方向恢复。[Peters 与 Bühlmann, 2014](https://arxiv.org/abs/1205.2536)\n\n![验证阈值下的有向 F1](test_f1.png)\n\n### 4. 数学上为什么梯度变强，却未必恢复更好\n\n代码保留不同长度的路径，最终读出统一除以 $M=2^{\\lceil\\log_2 d\\rceil}$。设单个主导环的门值乘积为 $\\rho=\\prod_{e\\in C}g_e$；忽略 soft-max 的多路径平滑与重复计数时，两个读出的近似形式是\n\n$\nC_{\\mathrm{raw}}\\approx\\log(1+\\rho),\\qquad\nC_{\\mathrm{norm}}\\approx\\log(1+\\rho^{1/M}).\n$\n\n对某条环边的 $\\log g_e$，相应导数近似为\n\n$\n\\frac{\\partial C_{\\mathrm{raw}}}{\\partial\\log g_e}=\\frac{\\rho}{1+\\rho},\\qquad\n\\frac{\\partial C_{\\mathrm{norm}}}{\\partial\\log g_e}=\\frac{1}{M}\\frac{\\rho^{1/M}}{1+\\rho^{1/M}}.\n$\n\n当 $\\rho$ 很小时，归一化能显著增强梯度。实际的 float64 机制探针验证了这一点：16 长环、门值 0.1 时，环边梯度范数从约 3.6e−16 增至 0.02045。它支持“缓解长环梯度过小”，不等于证明图恢复一定改善。分母是最终尺度 M，并非每条路径的实际长度，因此短环也会被重新缩放。\n\n另一边，在单个回归方程 $Y=bX+\\epsilon$、独立零均值噪声下，从零系数改为真实系数的总体平方损失收益为 $b^2\\operatorname{Var}(X)/2$。信号变弱时，这个收益按平方下降，结构惩罚未必同步下降。\n\n当前参数化是 $A=W\\odot G$，且 $|W|\\leq5$。减少 G 会降低结构惩罚，W 可以增大来补偿有效边权 A，但补偿受到上界限制。保存的诊断显示 normalized 在多档条件下把真实边的 |W| 推到约 5，最弱链图则把 G 和 A 一起压到接近零。这与过强惩罚的解释一致；不是已经证明的唯一原因。\n\n因此，值得保留的机制假设是“归一化改善某些候选环的梯度尺度”；目前不支持把它升级成“变量信息越弱，结构恢复就越好”。Normalization 不增加数据中原本不存在的辨别信息。\n\n### 5. 下一步最有判别力的实验\n\n优先检查损失之间的相对尺度：在每档强度内，用独立验证数据选择权重，并允许选择 0（关闭额外闭包项）；测试数据继续隔离。同时记录数据项和结构项的梯度范数，以及 G、W 和实际边权 A 的变化。这样可以区分“这一强度下确实不需要额外项”和“共用权重导致弱信号过度收缩”。\n\n如果目标是验证长路径机制，再单独扩大图规模、控制候选长环，同时匹配初始结构梯度大小；不要把一次小图的阴性结果外推到所有图规模，也不要只挑有提升的图族。真实恢复仍需同时报告有向 AP、F1、SHD、塌缩及长训练对照。\n\n### 完成情况与文件\n\n共完成 612 次正式拟合：264 次验证、320 次独立测试、28 次长训练检查；全部运行成功。另有 6 次冒烟拟合，仅验证流程，不纳入上述科学结论。\n\n主实验报告、原始拟合、输入数据、配对统计及图表保存在本目录；权重扩展检查在同级 normalization_continuous_20260928_boundary；四次扩展配置的长训练在同级 normalization_continuous_20260928_boundary_budget。所有工作均位于 CausalClosure 内。\n"

def main():
    folders=[BASE,ROOT/'results/normalization_continuous_20260928_boundary',ROOT/'results/normalization_continuous_20260928_boundary_budget']
    states=[json.loads((p/'STATUS.json').read_text()) for p in folders]
    assert all(s['status']=='complete' and s['failed']==0 for s in states)
    counts={phase:sum(s.get(phase,0) for s in states) for phase in ('validation','test','budget')}
    assert counts==dict(validation=264,test=320,budget=28),counts
    report=BASE/'分析报告.md'
    text=report.read_text().split('## 如何理解这些结果')[0].rstrip()
    report.write_text(text+'\n\n'+NOTE+'\n',encoding='utf-8')
    (BASE/'研究解读.md').write_text('# 连续数据恢复：结果解读\n\n'+NOTE,encoding='utf-8')
    src=Path(__file__);(BASE/'source'/src.name).write_bytes(src.read_bytes())
    images=list(BASE.glob('*.png'))
    assert len(images)>=6 and all(p.stat().st_size>1000 for p in images)
    verify=dict(states=states,fit_counts=counts,total_fits=sum(counts.values()),report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),finalizer_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),plots=[p.name for p in images])
    (BASE/'report_finalization.json').write_text(json.dumps(verify,ensure_ascii=False,indent=2))
    print('FINAL_REPORT_VERIFIED',verify['total_fits'],counts,str(report))
if __name__=='__main__':main()
