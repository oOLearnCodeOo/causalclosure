# Exp synthetic 数据生成

历史原始数据已按原字段复制到 `data/synthetic/{exp_linear,exp_nonlinear,gauss_linear,gauss_nonlinear}/`。
历史代码在 `legacy_exp/` 原样归档。精确的旧批量生成入口尚未确认。
**本入口是新协议 exp_sem_v1，不承诺逐位复现旧数据。**

## 生成模型

- ER 随机 DAG，d 个变量、准确 s0=er*d 条边，按拓扑顺序生成 X。
- Linear：边权均匀采样自 [-1.5,-0.5] 或 [0.5,1.5]，x_j=X_pa W_pa,j+noise。
- Nonlinear：默认使用现有 simulate_data_v2 的 MLP（100 个隐藏单元、sigmoid），也可选 mim。
- 噪声是未中心化的指数分布；`--noise-scale` 是 scale（均值），不是 rate，默认 0.2。
- 默认 n=10000、m=1..5。X 不标准化，以 float32 保存，图方向是 [source,target]。
- 两种 SEM 使用同一 DAG，但独立随机流。单独生成、同时生成、改变任务顺序或 worker 数不会改变同一个任务的图和 X。依赖版本变化仍可能影响结果。
- 每个文件保存 W_true、X、d/s0/er/m/seed/config；linear 额外保存 W_weighted。完整噪声、种子流、代码哈希和依赖版本写入 config 与 manifests/*.json。
- 默认不生成 G_obs/Mask，以避免无序实验不需要的开销；`--sample-num 1000` 可保存这两项。此选项不改变 W_true 或 X。

## 命令（在 SMNC_proj 根目录）

先 dry-run 检查，再删除 `--dry-run` 正式运行。建议独立新批次，避免与历史数据混合：

```bash
PY=/home/sfeng51/.conda/envs/uncertainty/bin/python
$PY data_generation/run_exp_data.py \
  --family both --dims 100 --ers 2 4 5 6 7 8 --mids 1 2 3 4 5 \
  --out data/synthetic/exp_generated_v1 --workers 4 --dry-run
```

独立入口：

```bash
$PY data_generation/run_exp_linear.py --dims 100 --ers 8 --out data/synthetic/exp_generated_v1
$PY data_generation/run_exp_nonlinear.py --dims 100 --ers 8 --out data/synthetic/exp_generated_v1
```

输出结构：

```text
exp_generated_v1/
  exp_linear/dag_data_d=100_s0=800_m=1_without_standardization_exp_linear.pt
  exp_nonlinear/dag_data_d=100_s0=800_m=1_without_standardization_exp_nonlinear.pt
  manifests/exp_linear_d100_er8_m1.json
  manifests/exp_nonlinear_d100_er8_m1.json
```

不覆盖任何已有目标。`--skip-existing` 会核对配置、代码/依赖版本和 SHA-256 后跳过；不匹配或不完整则报错。
不同节点用互不重叠的 --dims 或 --mids 分工，并使用同一 base-seed；默认每个 worker 1 个 BLAS 线程。
默认 ER 集合沿用 2,4,5,6,7,8；需要 ER3 时显式加入 3。无法容纳所需边数的小 d 会打印 SKIP。
大规模生成尚未由本次复制/代码创建操作启动。
