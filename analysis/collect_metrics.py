import os
import re
import shutil
from pathlib import Path

base_dir = Path("/scratch/sfeng51/uncertainty_proj/differentiable_framework/wg31_sweep_grid/dag_data_d=20_s0=100_m=1_without_standardization_gauss_linear")

# 统一存放拷贝出来的 metrics
out_dir = base_dir / "collected_metrics"
out_dir.mkdir(exist_ok=True)

# 匹配目录名中的超参数
# 例如：
# trial_0001__barrier_A__wi_10000__mi_10000__lr_0p01__mu_10__wb_5__z_m5
pattern = re.compile(
    r"trial_\d+__.*?__mu_(?P<mu>[^_]+)__wb_(?P<wb>[^_]+)__z_(?P<z>[^_]+)$"
)

for trial_dir in sorted(base_dir.glob("trial_*")):
    if not trial_dir.is_dir():
        continue

    m = pattern.match(trial_dir.name)
    if not m:
        print(f"[SKIP] 无法解析目录名: {trial_dir.name}")
        continue

    mu = m.group("mu")
    wb = m.group("wb")
    z_raw = m.group("z")

    # z_m5 -> z-5
    if z_raw.startswith("m"):
        z = "-" + z_raw[1:]
    else:
        z = z_raw

    # 源文件
    src = trial_dir / "metrics.json"
    if not src.exists():
        print(f"[MISSING] 找不到文件: {src}")
        continue

    # 目标文件名
    dst_name = f"metrics_mu{mu}_wbound{wb}_z{z}.json"
    dst = out_dir / dst_name

    shutil.copy2(src, dst)
    print(f"[OK] {src} -> {dst}")

print(f"\n全部完成，结果保存在: {out_dir}")