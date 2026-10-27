# new_hardgate: A New Linear Recovery Variant with an Actual Binary Structural Switch

## 1. What this is, and what it is not

This is an independent **linear experiment variant**, named `new_hardgate`, which does not override the existing method.
It adds `src/new_hardgate_linear.py` plus this directory's entry point, tests, and documentation; the original linear/nonlinear solver, historical replays, and the MPS entry point are not modified. It takes the same original continuous observational data X and jointly learns M/Z from a normal initialization; it does not use true-graph initialization, Order, synthetic back-edges, fixed W for graph repair, or an artificial edge-removal cost.

This version implements only the explicit bounded W/G case for linear, **it is not a nonlinear adaptation**, nor is it a bit-identical reimplementation of the old solver's optimizer. A working implementation of binary gating is not itself a guarantee of recovery accuracy; there is no full-budget performance conclusion yet.

## 2. Specific changes

Old soft-gate forward pass: `A = W_f * P`.
New hard-gate forward pass:

```
P = sigmoid(Z)
W_f = beta * tanh(M)
H_e ~ Bernoulli(P_e)
A_sample = W_f * H
```

The diagonal is strictly masked out. Each mask is one sample of the full graph, shared across all data rows; by default 4 graphs are averaged per update.
By default, the straight-through Binary-Concrete gradient is used:

```
noise = log(u) - log(1-u)
soft = sigmoid((Z + noise) / relaxation_tau)
hard = 1[Z + noise >= 0]
H_ST = hard + (soft - stop_gradient(soft))
```

The forward pass is actually 0/1; the backward pass uses the soft derivative — **this is a biased estimator**.
`relaxation_tau` changes the gradient surrogate; it does not change the Bernoulli probability `P=sigmoid(Z)`.
P is still what feeds into SMNC, **SMNC is not computed on the sampled H**.

### Exact guarantees and boundaries

- In a forward state where `H_e=0` is given, `W_f,e*H_e=0`; increasing that edge's magnitude alone cannot restore a direct connection.
- P can subsequently update and reopen the connection; this is not irreversible pruning, nor does every change in P flip the binary graph.
- Other nodes/paths can still substitute for the predictive function; this does not eliminate all statistical redundancy or parameter equivalence.
- `H_e=1` does not guarantee W is nonzero or exceeds the output threshold. This version adds no magnitude lower bound and does not force an open edge to be strong.
- The old per-sample inference `|W H|>=alpha => P>=alpha/beta` does not hold: a low-probability edge can still be sampled as 1.
- The final structural switch `H_hat=1[P>=kappa]` guarantees that the exported edges it turns on have P>=kappa.
- A finite regularizer **does not guarantee** that every sampled graph, H_hat, or the effective output graph is a DAG. The program reports is_dag, it does not silently apply a decycling post-process, and it does not label a completed training run as converged.

## 3. Where the data term, barrier, and closure act

Centered by the training sample mean, with Sigma=X.T@X/n, R(A)=0.5*tr((I-A).T Sigma (I-A)).
The new objective is:

```
mu * [ E_H R(W_f*H) + lambda1 sum |W_f|*P
       + lambda_weight ||W_f||^2 + lambda_prob sum P ]
+ h_s(W_f*P) + mu_cycle*C_gamma(P)
```

ST uses the mean of R over actual binary samples. L1 uses the exact expectation `E|WH|=|W|P`.
The additional magnitude regularizer and probability sparsity regularizer both default to 0; no new penalty is quietly added.
**The log-det barrier remains on the deterministic mean adjacency W_f*P, not on the random A_sample**, to avoid mixing in random domain rejections.
This is an explicit choice of this new protocol, and it does not thereby guarantee that every random graph is acyclic.

SMNC reuses the original code's soft max-plus recursion, with K=ceil(log2 d), final-scale, tau=.1:

| variant | difference |
|---|---|
| no_cycle | mu_cycle disabled, data term and barrier kept |
| raw | gamma=0 on the same raw closure |
| normalized | gamma=1, final scale divided by 2^K |

raw/normalized use the same temperature, mask, backend, and readout. By default head=float64, no logit clipping, backend=stable_gemm. exact is a small-dimension comparison; the new experimental subclass only uses a safe sentinel for the no-path logsumexp backward pass, the mathematical recursion itself is unchanged; production source code is not modified. Any numerical or performance conclusion still needs to be checked in practice.

### Optional: exact Bernoulli expectation

For independent edgewise Bernoulli variables and a linear squared loss:

```
E_H R(W H) = R(W P) + 0.5 sum_ij Sigma_ii W_ij^2 P_ij(1-P_ij)
```

`--fit-estimator exact_bernoulli` computes this full expectation and its gradient, with no MC variance and no ST bias.
**The second term cannot be omitted**: this is not the old soft-product objective. It has been checked against exhaustive mask-weighted enumeration and gradients on 2 nodes.
The default is still st_bernoulli. The two estimators must use different output directories and must not be mixed into the same comparison.

## 4. New training protocol and controls

Default T=5, 10000 accepted updates per stage, lr=3e-4, Adam=(.99,.999), beta=5, P initialized to .1, M initialized to 0;
mu=10 multiplied by .1 each stage, mu_cycle=.1 multiplied by .1 each stage; s=(1,.9,.8,.7,.6); L1=.03;
probability threshold .5, weight threshold .3, mc_samples=4. Training uses all of X, with no slicing and no standardization.

Adam is rebuilt at each stage; early stopping does not use the noisy objective. When a proposed update leaves the logdet domain of the mean adjacency, the parameters and Adam state are restored, the same mask is kept, lr is reduced, and the step is retried; rejections are not avoided by resampling the mask.
A new stage raises s when necessary and records requested/actual; a non-finite value or exhausted retries results in an explicit failure.

`--gate-modes soft hard` runs the same new optimizer under all **soft/hard × no_cycle/raw/normalized** combinations, six groups total.
The soft control only changes the data term back to R(WP), which is suitable for separating the effect of the gating design from normalization, but **it does not claim to be bit-identical to the old solver's configuration, initialization, early stopping, and results**.
`--config` can set NewHardGateConfig fields; it does not accept unknown fields from the old cfg_used or an implicit replay.

## 5. Running on the server

Run from the repository root, on a GPU-allocated compute node, in the original Python environment. Depends on Python>=3.10, NumPy, PyTorch.
DATA below follows the previous linear data location; this time we did not access the server to confirm it; if the directory has moved, only change DATA.

```bash
cd /scratch/sfeng51/SMNC_proj
git pull --ff-only
python -m unittest discover -s experiments/new_hardgate/tests -v

DATA='/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/gauss_linear'
R='experiments/new_hardgate/run_new_hardgate.py'
```

First precheck an existing d30/ER4/m1: reads the data but does not train and does not create output:

```bash
python "$R" --data-dir "$DATA" --out-dir results/new_hardgate/d30_er4_m1 \
  --dims 30 --ers 4 --seeds 1 --gate-modes hard \
  --device cuda --threads 4 --trust-pickle --dry-run
```

Full run of the new hard-gating three-arm comparison:

```bash
python "$R" --data-dir "$DATA" --out-dir results/new_hardgate/d30_er4_m1 \
  --dims 30 --ers 4 --seeds 1 --gate-modes hard \
  --device cuda --threads 4 --trust-pickle --resume
```

Six-group gating comparison, using a separate directory:

```bash
python "$R" --data-dir "$DATA" --out-dir results/new_hardgate/soft_hard_d30_er4_m1 \
  --dims 30 --ers 4 --seeds 1 --gate-modes soft hard \
  --device cuda --threads 4 --trust-pickle --resume
```

Exact Bernoulli expectation comparison, not the soft objective:

```bash
python "$R" --data-dir "$DATA" --out-dir results/new_hardgate/exact_d30_er4_m1 \
  --dims 30 --ers 4 --seeds 1 --gate-modes hard --fit-estimator exact_bernoulli \
  --device cuda --threads 4 --trust-pickle --resume
```

--seeds is the data m index; the training seed is determined by base+10000*d+100*ER+m and written into the manifest.
--trust-pickle should only be used for your own trusted old NumPy/pickle .pt files; it can be omitted for pure-tensor files.
Every requested combination must exist; duplicates, missing files, or a mismatched actual edge count or graph all produce an error.
File names follow d=..._s0=..._m=....pt, and must contain X/W_true, with X_test optional. The Order field is not passed into the model.

The program does not request Slurm, does not set up MPS, does not change CUDA_VISIBLE_DEVICES, and does not create a background worker.
Use the currently allocated GPU or an explicit --device cpu. Do not pass gauss_nonlinear into this entry point and call it a nonlinear adaptation.

## 6. Output and resuming

- summary.csv: SHD/F1/TP/FP/FN/edges/is_dag for each group's gate graph and effective graph separately; probability AP, mean-magnitude AP, and elapsed time. Different graph definitions are not merged into one SHD column.
- H=1[P>=.5] is the structural switch; A_hard=Wf*H is the deterministic hard export; A_mean=Wf*P is the mean graph.
- A_model: hard mode uses A_hard, soft uses A_mean; A_effective is further filtered by |A_model|>=.3.
  The soft and hard export rules differ, so comparisons should combine H, A_mean, and AP rather than looking at a single threshold alone.
- trace.json and snapshots/: the start/end of each stage and, every 1000 steps, saved M/Z/Wf/P/H/A along with the mean fit, exact-expectation fit, hard-export fit, s/lr. Within-stage changes are not replaced by the final score.
- initial.npz, final.npz, metrics.json, manifest.json: the actual initial value, final state, configuration, and hashes.
- The summary reconstructs the exported graph and the effective graph from W/P, checking metrics, file hashes, and the paired initial value.
- --resume only skips fits that are fully verified; it does not resume mid-run Adam state. On failure/interruption, use the original command plus --resume --retry-failed, which archives the old directory and retrains from the original seed.
- Changing the data selection/configuration/estimator/logging frequency/device/source files requires a new directory; mixed protocols or overwriting a corrupted-but-successful result are refused.

**Currently there are only code and math unit tests; it is not claimed that SHD improves, that it is faster than the old model, or that all compensation effects are fully eliminated.**
Binary sampling / biased gradients / probability thresholds introduce new issues; run a single case first before scaling up, and keep all seeds and negative results.

## 7. References and verification

See the official PyTorch documentation for the ST technique:
https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.gumbel_softmax.html
This code uses the binary logistic form, with an independent generator to avoid changing the global random state.
For Bernoulli masks and continuous-mask compensation background, see DCDI (arXiv:2007.01754);
this implementation's combination of logdet+SMNC is a new experiment, not a DCDI reproduction. See VALIDATION.md for verification details.
