export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; D=/tmp/claude-757400943/-home-local-ASURITE-hyan46-Causal-closure/4055dbca-6ed3-4d4d-8535-f176659f7568/scratchpad/sdcd_vs_smnc/two-cycle-dynamics; R=/home/local/ASURITE/hyan46/workspace/research/causalclosure; P="python3 $D/scripts/two_cycle_sdcd_probe.py --solver-file $R/src/differentiable_order_wg_newv2_debug.py"
# 6. ablations (not SDCD defaults): shift eps in power iteration, and power_iteration_n_steps
$P --out-dir $D/abl_shift0 --sdcd-shift-eps 0 --methods sdcd,sdcd_exact --mu-list 3,10,30 &> $D/logs/abl_shift0.log &
$P --out-dir $D/abl_shift1e-12 --sdcd-shift-eps 1e-12 --methods sdcd,sdcd_exact --mu-list 3,10,30 &> $D/logs/abl_shift1e-12.log &
for n in 1 5 50; do $P --out-dir $D/abl_niter$n --power-iteration-n-steps $n --methods sdcd --mu-list 10,30 &> $D/logs/abl_niter$n.log & done
wait
