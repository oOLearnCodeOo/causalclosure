# The Role of Normalization in Recovery: New Metrics, Bounds, and Run Instructions

## 1. What this studies, what changed

Given the same continuous observational X and normal initialization, we call the original solver.fit in full and compare three arms:

| Name | The one change relative to that sample's original normalized cfg_used |
|---|---|
| decomp | mu_cycle=0 |
| unnormalized | smnc_gamma=0 |
| normalized | no config change, retrained in full |

All parameters are jointly trained; no special graphs are generated, no cycles are planted, W is not frozen, no Order is added, and there is no initialization from the true graph. The new metrics do not enter the training objective, do not replace the data-fitting loss, and do not change the optimizer or the original budget.
Linear is an explicit bounded WG; for nonlinear, the "decomp" name is only used for command uniformity — it is actually the original no_cycle backbone, not an independent W/G decomposition. The original numerical backend, precision, clipping, and self-loop handling are all kept as-is.

This analysis studies the link **prediction dependence → continuous edge score → exported graph**, and does not presuppose that normalized has an advantage.
The detailed data/config pairing protocol is in [README.md](README.md). Full tests are in [VALIDATION.md](VALIDATION.md).

## 2. Fit vs. structure distinction

New additions to the existing recovery trajectories from analyze_recovery.py:

- skeleton_ap: AP for unordered node-pair connectivity, score max(|A_ij|, |A_ji|).
- direction_margin_mean: the mean (|A_ij|-|A_ji|)/(|A_ij|+|A_ji|) over true edges.
- direction_correct_fraction: the fraction of true edges strictly satisfying |A_ij|>|A_ji|.
- direction_tie_fraction / direction_zero_evidence_fraction: ties and both-sides-zero are reported separately.

A zero/zero pair is recorded as margin=0 and is not counted as direction-correct. The original nonlinear estimator has a sqrt-epsilon floor noise, so even a zero input-weight group may show a nonzero tie; the adjacency definition is not modified for the sake of this metric. A positive direction score for a small weight does not mean the edge has actually been recovered; recall, edge count, and the true edge's absolute score must still be reported.

AP merges ties with equal scores. A common positive rescaling does not change AP, so it helps distinguish ranking changes from threshold calibration. The true graph is used only for offline evaluation, not for selecting training updates or checkpoints.
fit_structure.csv maps structural metrics to the original fitting loss on the same evaluation matrix.
Look at the full trajectory at the predetermined checkpoints rather than cherry-picking the most favorable point for each method; do not compare total objectives across different families.

## 3. Difference between the continuous model and the exported graph: actually disabling the input, not just plotting

On a saved copy of the model, relations not included in the exported graph are actually removed: for linear, the corresponding A is zeroed; for nonlinear, the corresponding entire fc1 input weight group is disabled, while the existing mask is kept. There is no refitting, no writing back into the training state, and no additional DAG projection.

| Field | Definition |
|---|---|
| extraction_mse | ||f_theta(X_eval)-f_theta^B(X_eval)||_F^2 / (n_eval*d) |
| fit_delta | original fit score(exported-graph copy) − score(continuous model), can be negative |
| continuous_mse / exported_mse | elementwise MSE |
| continuous_fit_score / exported_fit_score | the raw data-fitting score under the same definition, without regularization |

Linear evaluates X centered by the **training mean**, keeping the training covariance's scale factor. Nonlinear keeps the original mse or log_mse formula, and does not treat the average of per-batch log losses as the loss over the whole evaluation set.

### Self-input must be listed separately

The original nonlinear forward pass may use diagonal input, while the exported graph removes the diagonal edges. So we additionally report: self_removal_prediction_mse, self_removal_fit_delta, and offdiag_extraction_mse. The latter only compares "the model with self-input removed" against the final exported-support model, avoiding attributing the diagonal term's effect entirely to the edge threshold. These squared errors are not additively decomposable.

### Controlling graph size, to avoid denser graphs trivially winning

By default we report both the original cfg.w_threshold and the top-scoring nonzero candidates at predetermined k=2d, 4d, 8d. requested_edges and selected_edges are kept separate; if there are fewer than k candidates, it is not padded with zeros; ties use a fixed stable ordering and are flagged. --oracle-topk can additionally export by the true s0, labeled only as an oracle sparsity diagnostic, and it does not enter the fit. Every record reports the output support's is_dag along with SHD/F1. If a cycle exists it is called a "support graph," never falsely called a DAG.

A small extraction gap by itself does not prove the causal structure is correct: an empty model, a wrong model, or an overly dense model can also be self-consistent. It must be judged together with the fit, AP/orientation, recovery metrics, and a similar number of retained edges.

## 4. Optional nonlinear functional-dependence diagnostic

--jacobian computes the sample RMS local partial derivative for the actual model:
J_ij=sqrt(mean_r[(partial f_j(x_r)/partial x_i)^2]), with matrix axes [source,target].
The AP/skeleton AP/orientation score of J are compared against the parameter-adjacency score, to check whether edges in the parameters correspond to actual functional dependence. It is not a total causal effect or an interventional effect, it does not replace the original estimator, and it does not participate in training. By default it fixes a random sample of up to 128 evaluation rows and saves their original row indices. Computed in small batches; samples are not mixed.

## 5. A one-step update at matched state: only at the original outer-stage boundary

The optional --one-step copies the three arms' models from the **starting state** of decomp's 2nd/4th successful stage, and calls the original minimize to perform one update for each. The original solver already re-establishes Adam at the start of every minimize call, so this follows that same behavior; it is not arbitrarily discarding mid-stage momentum while claiming to be a faithful replay.

All original parameters and the full training X participate in this update step; the true graph or the evaluation matrix is not used to compute the training gradient. mu, s, lr, and lr_decay come from the actual attempt; the cycle coefficient uses that stage's original schedule and is not reset to its initial value. When cycle_every>1, the first update may have no cycle term; cycle_applied states this explicitly, and identical results should not be interpreted as the feature being ineffective.

stage_boundary_one_step.csv records the before/after change in fit/AP/orientation, the change in true/false edge scores, and the actual coefficients. The corresponding full parameters are also saved. This is a local attribution diagnostic, not a new independent data repetition, and it does not guarantee a long-term recovery gain. There is no implementation of resuming training from an Adam checkpoint mid-stage. The original training snapshots and results are not modified.

## 6. Evaluation data source and leakage boundary

--eval-mode auto first prefers the X_test in the original .pt that was not passed to fit; when absent, it uses a fixed subset of the training samples, and every such record is explicitly labeled train_diagnostic_NOT_heldout. **Rows that were already trained on are never carved out after the fact and relabeled held-out.** --max-rows 1024 only limits evaluation cost; it does not reduce the original training data; 0 means evaluate all rows. --eval-mode test errors out directly when X_test is missing.

Optional --diagnostic-map eval_map.json:

```json
{
  "d=60/er=4/m=1": {
    "path": "/absolute/path/test_d60_er4_m1.npz",
    "key": "X",
    "training_x_sha256": "the x_sha256 of the corresponding task in manifest.json"
  }
}
```

The map must cover all data selected for this run. The external matrix must use the same variable order and the same units; whether it is actually independent is guaranteed by the generation process — the code cannot statistically prove independence, and only checks binding identity, shape, finiteness, and file/sample/index hashes. The external file must not be the same as the training file. Do not reconfigure the training preprocessing for the sake of this diagnostic.

## 7. Train first, on the server

Run on an existing compute node/GPU allocation, in the original Python environment; do not request Slurm, do not manage MPS, do not change CUDA_VISIBLE_DEVICES. Source read/write is confined to the experiment directory; the production src is completely unchanged.

```bash
cd /scratch/sfeng51/SMNC_proj
R=experiments/recovery_trajectories
python -m unittest discover -s "$R/tests" -v

export REF_LINEAR="$PWD/results/smnc_rep_0807_per_m_lambda"
export REF_NONLINEAR='/scratch/sfeng51/uncertainty_proj/differentiable_framework/gaussian_nonlinear_newv2_inter_output/no_order__mode=none__incmp=0__barrier=A__mu=0.3__muord=0__mucyc=0.1__lr=0.0002__gamma=1__tau=0.1__stau=0.1__hard=1__hidden=20'

TRUST_PICKLE=1 bash "$R/run_server.sh" linear --dry-run
TRUST_PICKLE=1 bash "$R/run_server.sh" nonlinear --dry-run

# Single case: original full cfg_used, not a shortened test budget
TRUST_PICKLE=1 ERS=4 MIDS=1 OUT=results/recovery_trajectories/linear/single_case \
  bash "$R/run_server.sh" linear --resume
TRUST_PICKLE=1 ERS=4 MIDS=1 OUT=results/recovery_trajectories/nonlinear/single_case \
  bash "$R/run_server.sh" nonlinear --resume

# After verifying the normalized replay, d60 / ER4,8 / m1..5: 30 fits per class
TRUST_PICKLE=1 bash "$R/run_server.sh" linear --resume
TRUST_PICKLE=1 bash "$R/run_server.sh" nonlinear --resume
```

If the reference directory moves, only change REF_LINEAR / REF_NONLINEAR. This time we did not access the server to confirm it still exists.
TRUST_PICKLE=1 should only be used for your own trusted historical .pt files; it can be omitted for pure-tensor files.
--resume skips fits that completed successfully and verified; after an interruption, --resume --retry-failed archives the old record and reruns from the original seed — this is not mid-stage checkpoint resumption. Do not mix a new configuration into an old output.

## 8. Computing in another terminal or work session, without competing for the training GPU

By default it uses CPU, and only analyzes complete fits with status=success, skipping in-progress fits and never reading a partially written snapshot. The two processes must use different write directories. Start with the single-case result below:

```bash
R=experiments/recovery_trajectories
python "$R/diagnose_recovery.py" \
  --out results/recovery_trajectories/linear/single_case \
  --analysis-out results/recovery_diagnostics/linear_single_v2 \
  --device cpu --threads 4 --snapshots stage_end --eval-mode auto \
  --max-rows 1024 --one-step --one-step-stages 2 4 --trust-pickle --resume

python "$R/diagnose_recovery.py" \
  --out results/recovery_trajectories/nonlinear/single_case \
  --analysis-out results/recovery_diagnostics/nonlinear_single_v2 \
  --device cpu --threads 4 --snapshots stage_end --eval-mode auto \
  --max-rows 1024 --jacobian --jacobian-rows 128 \
  --one-step --one-step-stages 2 4 --trust-pickle --resume
```

For a full batch run, change --out to the corresponding family's d60_er4_8, and use a new --analysis-out.
--snapshots all analyzes every snapshot; stage_end is recommended for the first round. Analysis can start as soon as one fit is complete, without waiting for the whole batch. Repeating the same command with --resume validates the cache and computes any newly completed fits; there is no automatic polling or a resident background service. Use a new analysis-out when changing analysis settings, evaluation data, or the analysis code/numerical environment; this does not retrigger training.
If the work session cannot access the server's files, results need to be uploaded; chat context alone cannot read the server's scratch space.

## 9. What results to report back, and how to interpret them

| File | What to look at |
|---|---|
| training paired.csv / trajectory_success.csv | The final difference and the actual recovery trajectory |
| fit_structure.csv | The correspondence between fit and parameter/Jacobian structural metrics on the same evaluation data |
| extraction_gap.csv | The difference between the continuous model and the output support after actually removing the input, comparing the same edge count |
| stage_boundary_one_step.csv | The local effect of a one-step update of the three original objectives, from the actual stage initial state |
| cycle_diagnostics.csv | Auxiliary cycle diagnostics; does not substitute for the recovery results |
| manifest.json / analysis_manifest.json / STATUS.json | Data, source code, configuration, completion status, and evaluation source |

Detailed models, export masks, and Jacobians are under records/. They are kept so specific edges can be traced, not just the favorable samples. Order: first confirm the original configuration replay; then look at AP/orientation at similar fit levels; then look at the exported-fit gap at the same edge budget; finally use the matched-state local update and the full trajectory to check the mechanism. A lower loss, a smaller gap, or fewer cycles should not by itself be taken as causal correctness.

## 10. Delivery status for this round

The code and tests are complete locally. GitHub reads work normally, but this round's code push was blocked by the platform, and no new commit was pushed; at the time of this check, main is still at f175e134dc90e957e1d483b2ef79dbd121a3d26b. Do not assume `git pull` alone gets you this code. The full package and the full/upgrade patch are for manual application after user review; there is no automatic overwrite or auto-commit script. This note reflects the delivery-time status and does not claim the repo will remain at this commit afterward.
