# 按已有 per-m 配置回放 linear 消融

入口：`run_linear_reference_ablation.py`。仅新增 linear 实验入口，不修改 nonlinear、
原 solver 或原来的固定配置消融程序。

## 为什么不能只重新写一个固定 lambda1 的命令

`smnc_rep_0807_per_m_lambda` 保存的是逐数据集的最终配置。目录名里的 z、mu policy
不能替代各个 `metrics.json` 的 `cfg_used`。这个入口直接读取它们，并从 JSON 的
`dataset_path` 和 `seed` 还原同一数据集/初始化，而不是重新计算分桶策略或重新调参。
它调用本仓库 `src/differentiable_order_wg_newv2_debug.py`，不调用之前简化的 ablation solver。

| variant | 相对于每个参考样本 cfg_used 的唯一变化 |
|---|---|
| `bounded_wg` | `mu_cycle = 0` |
| `closure_raw` | `smnc_gamma = 0` |
| `smnc`（可选核对） | 不改任何配置 |

`lambda1`、`z_init_offdiag`、`mu_init`、`mu_cycle_factor`、`cycle_every`、`tol`、
`warm_iter/max_iter`、threshold、head dtype、backend、logit clip 等全部保留每个样本的值。
例如 reference 为 z=-5、clip=50 时不会偷偷换成旧消融入口的 z=-4、clip=0。
不接受 CLI 的固定训练超参数覆盖，避免覆盖 per-m 配置；missing/extra cfg 字段直接报错，
不会从新默认值补全。参考必须是无 cues、无 hard mask、barrier_on=A 的 normalized SMNC。
两个修改的版本使用各自独立的进程；仍不是合并数据训练一个模型。

## 命令

从 CausalClosure 仓库根目录（服务器本地可能名为 SMNC_proj）运行：

```bash
git pull --ff-only

python experiments/component_ablation/run_linear_reference_ablation.py \
  --reference-root /scratch/sfeng51/SMNC_proj/results/smnc_rep_0807_per_m_lambda \
  --out-dir results/component_ablation/linear_per_m_lambda_matched_mps \
  --variants bounded_wg closure_raw \
  --device cuda --threads 1 --mps on --exclusive-gpu \
  --dry-run
```

dry-run 打印逐样本的 lambda1、z、mu 和 changed_cfg_fields，不启动 GPU 训练或 MPS。
确认清单后删除 `--dry-run` 即同时训练两个版本。自己可信的旧 NumPy/pickle .pt 文件
可加 `--trust-pickle`；不要对陌生文件使用此选项。

**这个新入口不需要 `--data-dir`、`--all-data` 或末尾的 `--` 分隔符。**
不指定筛选时使用 reference-root 下全部匹配的参考 metrics；数据路径来自每个 JSON。
如果这个根目录下存在重复的 policy/配置，同一个 (d,s0,er,m) 会明确报错；此时把
reference-root 精确指向对应的唯一 policy 子目录，不会擅自挑某个配置。
可选 `--dims 60 90 --ers 2 8 --seeds 1 2 3 4 5` 做子集，或 `--limit 1` 做单样本检查。

MPS 的所有权、UUID 选择和 client PID 检查复用 `run_parallel_ablation.py`：
`--mps on --exclusive-gpu` 只能在获批的整卡独占分配、无其他计算进程的情况下使用。
该参数不申请 GPU。已有站点配置的服务用 `--mps existing`，按需添加
`--mps-pipe-dir /path/to/approved_pipe`；不会关闭外部服务。
仍在运行的旧实验及其 managed MPS 生命周期要独立处理，不要在同一张卡上另开 controller，
也不要让外部客户端依赖一个马上会被旧 launcher 关闭的服务。普通双进程用 `--mps off`。

输出到新目录；不要使用旧 `linear_missing_mps` 的路径，也不要在它上面加 resume。
相同新命令加 `--resume` 可继续已校验的成功结果。配置、参考 JSON、数据或源码改变会拒绝续跑。

## 结果、解释和限制

输出为 `<out>/<variant>/d*_s0*_er*_result/m=*/{metrics.json,result.pt,train.log}`。
每次记录 `cfg_reference`、`cfg_used` 和 `changed_cfg_fields`，并存储参考 JSON 和数据哈希。
数据只作 tensor 读取和校验，真图仅用于验证/评估，不传入 solver。

保存 raw、从连续 A 计算的 topk、以及 `topk_after_threshold`（从先阈值化的 A 再排名）。
后者只对齐“先阈值后 TOPK”的口径，不宣称不同库在 ties 时逐位一致；跨历史结果比较应明确
具体排名规则。导出连续 A 和阈值 A，以便必要时统一重算。
`summary.csv` / `paired_summary.csv` 在进程结束时汇总新版本，配对只用双方成功的同一 m。
历史 normalized 指标保留在 reference 数据中，不自动伪装成已经重新运行的第三组。

配置相同不等于已经验证旧结果可逐位复现：旧源码/硬件若不同，仍需验证。
可另用一个新 out-dir、`--variants smnc --limit 1` 回放原配置核对。
这不消除历史参数选择中的测试集泄漏风险，也不代表某方法经独立公平调参后的最佳表现。
MPS 总时间不是独占 GPU 的方法 runtime，新增程序不改变 solver 的成功训练轨迹，
但只对 outer stages 成功数量及输出有限性做附加核查，不声称修复历史 solver 的全部域检测边界。

## 验证

新增 12 项 CPU 测试通过，包括逐样本 lambda/mu 保留、单字段干预、缺字段拒绝、重复配置拒绝、
直接调用同一 solver 的数值一致性、两个独立 CPU worker、resume/corruption/config guards。
测试使用合成 reference JSON 和小型数据；未读取服务器上的实际 smnc_rep_0807_per_m_lambda
结果文件，未运行真实 CUDA/MPS，也未验证其全量历史结果已精确复现。

```bash
python -m pytest -q experiments/component_ablation/tests/test_linear_reference_ablation.py
```
