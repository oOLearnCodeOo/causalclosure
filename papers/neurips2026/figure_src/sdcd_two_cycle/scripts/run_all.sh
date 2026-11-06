#!/bin/bash
# Reproduces every run in this folder. Run from anywhere.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
D=/tmp/claude-757400943/-home-local-ASURITE-hyan46-Causal-closure/4055dbca-6ed3-4d4d-8535-f176659f7568/scratchpad/sdcd_vs_smnc/two-cycle-dynamics; R=/home/local/ASURITE/hyan46/workspace/research/causalclosure
P="python3 $D/scripts/two_cycle_sdcd_probe.py --solver-file $R/src/differentiable_order_wg_newv2_debug.py"
# 0. reproduction of archive with the verbatim copy of the repo runner
(cd $R && python3 $D/scripts/two_cycle_probe_orig_copy.py --solver-file $R/src/differentiable_order_wg_newv2_debug.py --out-dir $D/repro_mu80_steps500 --d 64 --short-length 8 --long-lengths 24,32,40,48 --rho 0.8 --q 0.2 --mu-cycle 80 --steps 500 --num-threads 2 --no-plots)
python3 $D/scripts/compare_repro.py $R/results/two_cycle_ablation_L8_d64/mu80_steps500 $D/repro_mu80_steps500 $D/repro_mu80_steps500_vs_archive.csv
# 1. same check through the extended runner
$P --out-dir $D/newrunner_check_mu80_steps500 --methods logdet_only,raw,smnc --mu-list 80 --steps 500 &> $D/logs/newrunner_check.log &
# 2. main SDCD grid (paper protocol, 5000 updates)
$P --out-dir $D/sdcd_main_mu1_3 --methods sdcd,sdcd_nologdet --mu-list 1,3 &> $D/logs/sdcd_main_mu1_3.log &
$P --out-dir $D/sdcd_main_mu10_30 --methods sdcd,sdcd_nologdet --mu-list 10,30 &> $D/logs/sdcd_main_mu10_30.log &
$P --out-dir $D/sdcd_main_mu100_300 --methods sdcd,sdcd_nologdet --mu-list 100,300 &> $D/logs/sdcd_main_mu100_300.log &
# 3. exact-Perron ablation (no power iteration)
$P --out-dir $D/sdcd_exact_all --methods sdcd_exact --mu-list 1,3,10,30,100,300 &> $D/logs/sdcd_exact_all.log &
# 4. strength-flipped: short path gates 0.95 (GM_short=0.782 > every GM_long); and the suggested 0.9 (GM 0.746, NOT flipped)
$P --out-dir $D/flip_rs095_sdcd --rho-short 0.95 --methods sdcd,sdcd_nologdet --mu-list 1,3,10,30,100,300 &> $D/logs/flip_rs095_sdcd.log &
$P --out-dir $D/flip_rs090_sdcd --rho-short 0.90 --methods sdcd --mu-list 3,30 &> $D/logs/flip_rs090_sdcd.log &
# 5. strength-flipped reference for the walk-based heads (mu=80, 5000 updates)
$P --out-dir $D/flip_rs095_raw_smnc --rho-short 0.95 --methods logdet_only,raw,smnc --mu-list 80 &> $D/logs/flip_rs095_raw_smnc.log &
wait
# 6. ablations (not SDCD defaults): shift eps in power iteration, and power_iteration_n_steps
$P --out-dir $D/abl_shift0 --sdcd-shift-eps 0 --methods sdcd,sdcd_exact --mu-list 3,10,30 &> $D/logs/abl_shift0.log &
$P --out-dir $D/abl_shift1e-12 --sdcd-shift-eps 1e-12 --methods sdcd,sdcd_exact --mu-list 3,10,30 &> $D/logs/abl_shift1e-12.log &
for n in 1 5 50; do $P --out-dir $D/abl_niter$n --power-iteration-n-steps $n --methods sdcd --mu-list 10,30 &> $D/logs/abl_niter$n.log & done
wait
