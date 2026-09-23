# 两个消融任务并行运行：普通模式 / MPS

新增 `run_parallel_ablation.py`，只负责启动、验证、等待和清理独立进程。
原来的四份 solver/runner 不变：不改变模型、初始化、loss、精度、训练步数或评估方式。
一个进程跑一个 variant，各自遍历选定数据集；不是把多个数据集合在一个模型里。

## 本次补跑

Linear 默认同时运行 `bounded_wg` 和 `closure_raw`，不重跑 DAGMA 或 normalized SMNC。
前者是 bounded-WG、无 closure；后者是同一 bounded-WG 加 gamma=0 closure。
两者都包含 boundedness，不要把 `bounded_wg` 误叫成自由权重的 `wg`。
与已有 SMNC 比较前，仍须核对原来的实际超参数和数据；并行启动器不会自动从旧结果推断参数。

从 CausalClosure 仓库根目录，在**已经分配 GPU 的计算作业/终端内**运行：

```bash
python experiments/component_ablation/run_parallel_ablation.py \
  --family linear \
  --data-dir /scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear \
  --out-dir results/component_ablation/linear_missing_mps \
  --variants bounded_wg closure_raw \
  --mps on --exclusive-gpu \
  -- --all-data
```

`--` 前是启动器参数，后面是**两组共同使用**的原 runner 参数。
例如 `-- --all-data --lr 3e-4 --lambda1 0.03` 会原样传给两组；这些只是语法例子，
不是声称它们匹配你已有 SMNC 的配置。默认继承原消融 runner 的参数，不另行调参。
`--data-dir`、`--out-dir`、`--variants`、`--device`、`--threads` 等由启动器控制，
不能放到 `--` 后覆盖；也不在这个启动器中夹带官方 CPU baseline。

在 `--` **前**加 `--dry-run` 只打印两条计划命令，不创建目录、不启动 CUDA/MPS，
也不验证硬件、权限或数据内容。只测试子集可在 `--` 后使用：
`--dims 60 90 --ers 2 8 --seeds 1`，不写 `--all-data`。

## MPS 选项

| 选项 | 行为 |
|---|---|
| `--mps off`（默认） | 普通独立双进程，不启动 MPS。GPU 模式使用私有空 pipe，避免误连默认 MPS 服务。 |
| `--mps on --exclusive-gpu` | 确认整卡独占分配且站点允许用户启动 MPS 后，在私有本地 pipe 启动自己的控制器。 |
| `--mps existing` | 连接站点已配置的服务，保留其 CUDA_VISIBLE_DEVICES 和资源上限，从不关闭该服务。 |

**`--exclusive-gpu` 只是用户确认，不会替你申请 GPU、改 compute mode 或把共享卡变为独占。**
不应在登录节点、别人的 GPU、MIG 分片或未获许可的共享 GPU 上使用 managed `on` 模式。
站点禁止自行启动时使用管理员配置的服务，不要 sudo 绕过规定。

Existing 模式优先用 `--mps-pipe-dir`，其次继承 `CUDA_MPS_PIPE_DIRECTORY`，
两者都没有时查询 NVIDIA 的传统默认 `/tmp/nvidia-mps`。只能连接站点批准的 pipe。
若已有该环境变量或 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`，on/off 会拒绝启动，
提示使用 existing；不会取消站点 MPS 配额。无查询服务权限时也会明确失败。

```bash
# 普通双进程：使用另一个输出目录，与 MPS 的结果/计时分开。
python experiments/component_ablation/run_parallel_ablation.py \
  --family linear \
  --data-dir /scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear \
  --out-dir results/component_ablation/linear_missing_plain \
  --variants bounded_wg closure_raw --mps off \
  -- --all-data
```

本实现使用 `nvidia-cuda-mps-control -d` 和传统交互命令（Legacy MPS v2 接口，
面向 Linux / A100 / CUDA 12.x 的部署方式）。新 v3-only 管理接口不在本次适配范围；
命令不可用就报错，不冒充已经启用 MPS。程序不会自动安装驱动、改变 MIG 配置或 reset GPU。

## 如何判断 MPS 真的启用

on 模式先在保留 Slurm 设备限制的短进程中，用 CUDA driver 解析实际可见 GPU UUID，
只将该 UUID 传给自己的 controller 和 clients，避免将 Slurm 逻辑编号当作物理编号。
要求只看见一块 GPU；若卡上已有计算进程、MIG 已启用或计算被禁止，会拒绝启动。
不要手工把作业的 CUDA_VISIBLE_DEVICES 改成整台节点的 GPU 列表。

每个训练 worker **在自己的 PID 中**创建 CUDA context，然后检查：

```text
get_server_list
get_client_list <server_pid>
```

必须找到自身 PID 才写入 `mps_verified: true`。所有 worker 验证通过后才释放共同的
启动屏障，并在同一 PID 里执行原 runner，不是只验证一个无关的小探针。
如果服务器没有启动成功、连接失败、权限不允许查询，或容器 PID namespace 无法对应，
会明确失败并停止本次 workers，而不是静默退回普通 CUDA。

默认**不设置 50/50 上限**，由 MPS 调度共享算力。
可选 `--active-thread-percentage 50` 是每个 client 的可用线程上限，
既不是显存一分为二，也不保证每个任务获得 50% 算力；它也可能降低吞吐量。
Existing 模式取该值与继承的上限中较小者，不能提升站点配额。
不提供自动显存分区；仍可能 OOM，先测代表性数据集。

## Nonlinear

同一个启动器支持 `--family nonlinear`。因为已有 normalized 结果，nonlinear 默认只补
`closure_raw`；需要做普通/MPS并行吞吐测试时可明确选择两组：

```bash
python experiments/component_ablation/run_parallel_ablation.py \
  --family nonlinear \
  --data-dir /scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_nonlinear \
  --out-dir results/component_ablation/nonlinear_parallel_mps \
  --variants closure_raw smnc --mps on --exclusive-gpu \
  -- --all-data
```

上面的命令**会重跑 smnc**；只补缺失结果就写 `--variants closure_raw`。
Nonlinear 不存在独立的 decomposition-only 版本，启动器不会虚构该实验。

## 输出、续跑、异常和计时

```text
results/component_ablation/linear_missing_mps/
├── bounded_wg/             # 原 runner 的独立输出、manifest、summary 和结果
├── closure_raw/            # 原 runner 的独立输出
├── parallel_manifest.json  # 启动参数、源码哈希和模式
├── parallel_status.json    # 各进程退出码、MPS验证、整体耗时、清理状态
└── launches/<本次启动ID>/
    ├── bounded_wg.log
    ├── closure_raw.log
    ├── *.ready.json        # worker PID 和已核验的 MPS server PID
    ├── status.json
    └── mps_logs/           # 仅 on 模式，保留 controller/server 诊断日志
```

当前只汇总进程状态，**不跨 worker 目录自动合并科研结果**；每个目录只有一种方法时，
原 runner 的 paired_summary 没有跨方法配对是正常现象，不能解读为没有改善。
后续按相同 d/s0/m 对齐结果；已有 benchmark 只有在配置/数据/评估一致时才能作受控对照。

相同命令在 `--` 前加 `--resume`，继续交给各 runner 校验和跳过成功结果。
更改 MPS 模式、线程上限、共同参数或源码时采用新 out-dir，不混合新的计时条件。
旧的独立进程输出目录不能直接伪装成本启动器的 manifest。

默认每进程 1 个 CPU 线程；至少确保作业分配能承载两个 worker。
启动器会等待两组结束，适合直接放在 sbatch 脚本内，不需要 nohup 或 shell 的后台 `&`。
任一任务失败，最终返回非零；默认让另一个任务完成，`--fail-fast` 可提前停止其余 worker。
SIGINT/SIGTERM 会先请求自己的 workers 退出、同步待完成 GPU 工作，再关闭**自己创建的**
控制器；existing 服务永远不发 quit。清理命令都使用本次的私有 pipe，不执行全局 pkill。
30 秒仍不退出时才强制结束本次 worker，并记录警告：强杀 MPS client 可能影响共享 server。
SIGKILL、节点宕机等不能保证自动清理，按日志和站点指引处理残留，勿盲目停止其他服务。

`training_wall_seconds` 是启动屏障释放到全部 worker 退出的总时间，
`wall_seconds` 包含启动与 MPS 清理。两者都不是论文中的独占 GPU 单方法 runtime。
是否加速应在同一组数据、参数和预算下比较普通/MPS的全部任务完成时间；不承诺固定倍率。
并行模式只增加利用空闲 GPU 资源的机会，不保证比普通双进程更快或 GPU 占用达到 100%。

## 本次验证范围

启动器回归测试：38 passed。覆盖普通 CPU 双进程确实重叠运行、退出码、SIGTERM、
resume/config guard、错误参数、客户端 PID 校验、MPS 资源上限、UUID 选择、私有 pipe、
控制器所有权及 cleanup。**MPS/硬件交互部分使用 mock，不是真实 MPS 测试。**

加上现有两份 linear 回归测试，本次共 68 passed / 8 skipped；8 项跳过为
5 项未提供历史参考模块的对照和 3 项未安装官方 dagma 包的对照。
本次未重跑 nonlinear solver 的完整回归测试。

另实际通过原 linear runner 的 CPU 并行 smoke：`bounded_wg` 和 `closure_raw`
各 20 步、两个独立进程、均成功。不将这一小规模检查当作科研精度或GPU加速证据。
本次环境 Python 3.13.5 / PyTorch 2.10.0+cpu / NumPy 2.3.5，无 CUDA。
尚未在 A100、ASU集群或真实 NVIDIA MPS daemon 上测试，也未跑用户完整数据。

```bash
python -m pytest -q experiments/component_ablation/tests/test_parallel_ablation.py
python experiments/component_ablation/run_parallel_ablation.py \
  --family linear --variants bounded_wg closure_raw --smoke --device cpu --mps off \
  --out-dir results/component_ablation/parallel_cpu_smoke
```

## 官方接口参考

- NVIDIA MPS 环境变量、UUID 映射与线程上限：
  https://docs.nvidia.com/deploy/mps/appendix-environment-variables.html
- NVIDIA MPS 启停和 private pipe：
  https://docs.nvidia.com/deploy/mps/common-tasks.html
- 传统 control/client PID 查询接口：
  https://docs.nvidia.com/deploy/mps/mpsv2-interface.html
- Slurm MPS 配置与设备编号约定：
  https://slurm.schedmd.com/gres.html
