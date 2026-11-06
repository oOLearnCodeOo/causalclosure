#!/bin/bash
# Every run in attack-fidelity. Problem = paper two-cycle probe (d=64, L_s=8, L_l 24..48, rho .8, q .2, fid 5, s 1, float64, delta .1).
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
D=/tmp/claude-757400943/-home-local-ASURITE-hyan46-Causal-closure/4055dbca-6ed3-4d4d-8535-f176659f7568/scratchpad/sdcd_vs_smnc/attack-fidelity
P="python3 $D/attack_runner.py"
cd $D
# A. constant-weight fine grid (fills gaps of {1,3,10,30,100,300}); SGD lr .2, 5000 updates
$P --out-dir A_const_lo  --mu-list 5,7,15,20,25 &> logs/A_const_lo.log &
$P --out-dir A_const_hi  --mu-list 40,50,60,80,150,200 &> logs/A_const_hi.log &
# B. SDCD linear ramp 0->mu over the whole 5000-update budget, no freeze
$P --out-dir B_ramp      --schedule linear --mu-list 10,30,100,300,1000,3000 &> logs/B_ramp.log &
# C. SDCD linear ramp + freeze_gamma_at_dag (B>0.01 DAG check every 20 updates)
$P --out-dir C_rampfreeze --schedule linear --freeze --mu-list 10,30,100,300,1000,3000 &> logs/C_rampfreeze.log &
# D. faster ramp (1000 updates) then hold, with freeze
$P --out-dir D_ramp1000freeze --schedule linear --ramp-steps 1000 --freeze --mu-list 30,100,300,1000 &> logs/D.log &
wait
# E. Adam (SDCD optimizer), lr 0.02: SDCD const, SDCD ramp+freeze, and raw/SMNC references
$P --out-dir E_adam_const --optimizer adam --lr 0.02 --mu-list 1,3,10,30,100 &> logs/E1.log &
$P --out-dir E_adam_rampfreeze --optimizer adam --lr 0.02 --schedule linear --freeze --mu-list 10,30,100,300,1000 &> logs/E2.log &
$P --out-dir E_adam_rawsmnc --optimizer adam --lr 0.02 --methods raw,smnc --mu-list 60,80 &> logs/E3.log &
wait
# NOTE: the E_adam_rawsmnc job above was stopped after mu=60, L_l=24,32 (folder renamed E_adam_rawsmnc_a);
# the remainder was run in parallel:
# $P --out-dir E_adam_rawsmnc_b --optimizer adam --lr 0.02 --methods raw,smnc --mu-list 60 --long-lengths 40,48
# $P --out-dir E_adam_rawsmnc_c --optimizer adam --lr 0.02 --methods raw,smnc --mu-list 80 --long-lengths 24,32
# $P --out-dir E_adam_rawsmnc_d --optimizer adam --lr 0.02 --methods raw,smnc --mu-list 80 --long-lengths 40,48
