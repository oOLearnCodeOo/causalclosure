# Normalization follow-up protocol

Protocol fixed before scientific execution. This turn prepares code and performs self-tests/smoke tests only. The user starts the full run; no monitoring automation is installed.

## Implementation
All writes stay inside /scratch/sfeng51/SMNC_proj/CausalClosure; run outputs stay in results/. Existing core and prior experiments remain unchanged. Reuse the original LinearAblationSolver._stage optimizer, DAGMA term, bounded weights, gate initialization and retry rules. Add masks, common checkpoints, activation schedules and a detached gradient-matching control. Hash and snapshot sources at launch and verify them before summarization.

## Experiment 1: common warmup
- d=8, n=2000, chain and 12-edge sparse DAG; strengths 0.4 and 0.1; independent equal-variance Gaussian noise; shuffled variables, no standardization or marginalization.
- Arms: baseline, immediate raw, immediate normalized, delayed raw, delayed normalized. Baseline retains DAGMA and has no extra closure.
- Stages: 5000,5000,5000,5000,10000 nominal updates. Original mu starts at 10 and decays by 0.1; closure alpha also decays by 0.1.
- Compute stage 1 once without closure. Baseline and delayed arms load identical M/Z, hash verified. Delayed closure multiplier: stage 1 zero, stage 2 one-half, stages 3–5 one. Immediate multiplier: one throughout.
- Original optimizer resets Adam each stage for all arms. Nominal total budgets match. Shared-prefix work and retries are recorded separately.
- This tests a combined delay-plus-ramp policy, not separate delay versus ramp effects. Head precision remains float32 as in the previous experiment.

## Experiment 2: candidate-cycle diagnostic
- d=28, n=2000, independent chain blocks of 4,8,16 nodes, strength 0.4, shuffled variables.
- True graph always DAG. Oracle masks allow all true edges plus one back edge per block (mixed), or only the 16-node block back edge (single16). Candidate-external edges are excluded from both prediction and closure.
- The mask uses truth and supports mechanism conclusions only, not unrestricted causal-discovery claims.
- Arms: baseline, delayed raw, delayed normalized, delayed raw_matched. Stages 2500,2500,2500,2500,5000; shared baseline stage 1 and same delayed ramp; float64 heads for all arms to isolate the mechanism from underflow.
- At each raw_matched iterate compute both closure gradients with respect to z at that same point; multiply raw loss by detached ||grad_norm||/||grad_raw||. This preserves raw direction and matches normalized total gradient norm locally. It is an adaptive-gradient control, not a fixed objective. Both zero: ratio 1; raw zero/normalized nonzero: explicit failure.
- raw_matched copies normalized's validation-selected alpha to match coefficient schedules; only its threshold is separately selected. Ordinary raw tunes alpha independently.
- Fixed-gate probes 0.01,0.1,0.5 record block gradients, total matching and cosine. Check single-cycle collinearity. Recovery diagnostics record back-edge removal AND true-edge retention per block.

## Selection and evaluation
- Fresh validation seeds 3100,3101,3102; held-out seeds 3200..3207. Test data created after selection.json is locked.
- Per case/arm tune alpha in {0,0.1,1,10,100} and threshold in {0.01,0.03,0.05,0.1,0.2}. Alpha 0 reuses baseline. Failed validation candidates are ineligible. Maximize mean directed F1; ties use AP, then smaller alpha and threshold. Alpha 100 is flagged as unresolved upper boundary.
- Primary endpoint: per-seed macro directed-F1 difference normalized-warm minus raw-warm across four experiment-1 cases. Also AP, F1 at common threshold .05, SHD (reversal counts twice), DAG rate, collapse (<1e-6 max edge weight). Never pool the two experiments.
- 10000 bootstrap resamples at seed level, conditional on validation selections. Per-case contrasts exploratory, no multiplicity adjustment. A failed selected test prevents scientific averaging.
- Save data, snapshots, common checkpoints, all A/W/G and M/Z, traces, attempts, diagnostics, selection and metrics. Generate summaries and send_to_assistant.tar.gz automatically. DONE only after successful summaries and packaging.
- Smoke uses one validation/test seed, fewer samples and 18 updates, explicitly labeled as non-scientific.
