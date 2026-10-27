# Work-Session Handoff: The Normalization Mechanism in Continuous-Data Recovery

Goal: with the same observational X, the same normal initialization, and the original full fitting objective, jointly train all parameters and compare decomp / unnormalized / normalized.
Do not revert to synthetic cycles, planted back-edges, frozen W, or hand-edited costs, and do not turn this into a new regression-function competition.
The main comparison is decomp-normalized; raw is for attribution only, and the three arms are not required to form a monotone progression. Nonlinear's no_cycle is not an independent WG. Order is out of scope for this round.

Code directory: experiments/recovery_trajectories. Training follows the original per-sample cfg_used; do not use the small budget from the local unit tests.
The boundary between source and tests is in VALIDATION.md; metric definitions and run commands are in METRICS.md.
This round's push did not succeed (blocked by the platform); the user needs to apply the delivery patch first. Do not say that a plain `git pull` gets you this code.

First verify the normalized replay against the old results; the old linear history has mixed configurations and cannot pass as a strict pairing.
The data, config intervention, and actual initial values of the three new fit arms must match; failures/missing runs must not be given a filler empty-graph score.

Analysis order:
1. trajectory_success.csv / fit_structure.csv: directed/skeleton AP, orientation score, TP/FP/FN at similar fit levels.
2. extraction_gap.csv: extraction_mse/fit_delta after actually disabling the input; compare at the same edge budget, with the self-input effect listed separately.
3. stage_boundary_one_step.csv: starting from decomp's actual stage 2/4 starting state, call the original minimize once for each arm (which already re-creates Adam). This is not claimed to be a replay of mid-stage momentum, nor a new independent recovery repetition; the original X and all parameters participate in the update, and graph labels are used only for offline evaluation.
4. The nonlinear Jacobian is a local functional dependence, not an intervention/total effect. The cycle metrics only help explain recovery changes.

Evaluation: when auto mode has no X_test, it is explicitly labeled train_diagnostic_NOT_heldout; a training subsample is never called a test set.
The external evaluation map is bound to the training X hash and uses the same variable order/units; it does not change the original training preprocessing.

Parallelism: run diagnose_recovery.py --resume in another CPU terminal, reading only successful fits and writing to an independent analysis-out; repeated execution processes newly completed tasks. This is not an automatic background service. When there is no server file access, request that results be uploaded rather than claiming computation happened out of thin air.

Results needed: training manifest/paired/trajectory/cycle/status; analysis fit_structure/extraction_gap/stage_boundary_one_step/STATUS and analysis_manifest. Positive, negative, and zero differences are all kept; do not cherry-pick a favorable seed.
Fewer cycles / a smaller gap / lower fit error cannot individually prove correct structure; they must be interpreted together with AP/orientation/SHD and the parameter trajectory.
