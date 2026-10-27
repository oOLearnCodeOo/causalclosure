import os
import re
import shutil
from pathlib import Path

base_dir = Path("/scratch/sfeng51/uncertainty_proj/differentiable_framework/wg31_sweep_grid/dag_data_d=20_s0=100_m=1_without_standardization_gauss_linear")

# A single place to store the copied-out metrics
out_dir = base_dir / "collected_metrics"
out_dir.mkdir(exist_ok=True)

# Match the hyperparameters in the directory name
# Example:
# trial_0001__barrier_A__wi_10000__mi_10000__lr_0p01__mu_10__wb_5__z_m5
pattern = re.compile(
    r"trial_\d+__.*?__mu_(?P<mu>[^_]+)__wb_(?P<wb>[^_]+)__z_(?P<z>[^_]+)$"
)

for trial_dir in sorted(base_dir.glob("trial_*")):
    if not trial_dir.is_dir():
        continue

    m = pattern.match(trial_dir.name)
    if not m:
        print(f"[SKIP] Could not parse directory name: {trial_dir.name}")
        continue

    mu = m.group("mu")
    wb = m.group("wb")
    z_raw = m.group("z")

    # z_m5 -> z-5
    if z_raw.startswith("m"):
        z = "-" + z_raw[1:]
    else:
        z = z_raw

    # Source file
    src = trial_dir / "metrics.json"
    if not src.exists():
        print(f"[MISSING] File not found: {src}")
        continue

    # Destination file name
    dst_name = f"metrics_mu{mu}_wbound{wb}_z{z}.json"
    dst = out_dir / dst_name

    shutil.copy2(src, dst)
    print(f"[OK] {src} -> {dst}")

print(f"\nAll done, results saved in: {out_dir}")