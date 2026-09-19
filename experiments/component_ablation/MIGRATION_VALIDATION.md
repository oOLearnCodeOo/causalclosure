# 本次迁移校验

## 文件完整性

本次将指定源提交中的四个 solver/runner 和三份测试复制到
`experiments/component_ablation/`。七个文件在目标仓库创建的 Git blob SHA
均与源文件 SHA 完全一致，逐文件记录在 `SOURCE_MANIFEST.json`。
没有修改算法、默认参数、import、指标定义或训练规则。

新的 README 负责说明 CausalClosure 的目录与结果路径；不保留会引导用户切换到旧仓库
分支的过时运行命令。目标仓库既有 src、runners、baselines 和 experiments/probes
不在本次修改范围，原仓库也不修改。

## 本次实际执行的测试

在本地迁移后的目录布局下执行：

```bash
python -m pytest -q \
  experiments/component_ablation/tests/test_smnc_linear_ablation.py \
  experiments/component_ablation/tests/test_smnc_linear_ablation_audit.py
```

结果：**30 passed / 8 skipped**。其中 5 项跳过是未设置历史 newv2 模块路径，
3 项跳过是未安装官方 dagma 包。环境为 Python 3.13.5、PyTorch 2.10.0+cpu、
NumPy 2.3.5，无 CUDA。

本次没有重新执行 nonlinear 数值测试；对其 solver、runner、测试代码做了完整的
源/目标 Git blob 校验，并保留原有同层 import 和 tests 的相对布局。
源提交曾记录的测试结果不是本次运行结果，不在此重复认定为通过。

未运行用户完整 linear/nonlinear 数据、A100/CUDA 或官方包数值对照；
本次是代码迁移，不是新一轮科研实验。服务器上可执行完整测试：

```bash
python -m pytest -q experiments/component_ablation/tests
```

未提供历史参考模块或官方包的项目会明确 skipped；需要对应依赖后才能实际运行。
