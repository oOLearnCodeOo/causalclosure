# Continuous Data Normalization: Next-Round Experiment Run Instructions

Scheme 1 (shared warmup before turning on the structural term) and Scheme 2 (long/short candidate cycle and gradient-matching control) have been implemented. You start the formal experiments; no continuous assistant monitoring is needed. All new code is in this directory, and all results go under /scratch/sfeng51/SMNC_proj/CausalClosure/results. The original core solver was not modified.

## 1. Launching the background experiment on the server

Run in your VS Code server terminal, in an already-allocated compute session:

~~~bash
cd /scratch/sfeng51/SMNC_proj/CausalClosure
conda activate uncertainty
bash experiments/normalization_followup/launch.sh 8
~~~

8 is the number of parallel processes, each using one compute thread. The launch command returns immediately, printing the PID, the result directory, and the check command. Each launch creates a new result directory and does not overwrite an old experiment. Do not repeat the launch command just to check progress, or it will start another round of experiments.

nohup allows the process to keep running after the terminal connection is closed; if the current compute node belongs to a SLURM job, the experiment will still terminate when the job's resources expire or are cancelled — nohup does not extend the SLURM time limit.

## 2. Run this once when you want to check

~~~bash
cd /scratch/sfeng51/SMNC_proj/CausalClosure
bash experiments/normalization_followup/check.sh
~~~

By default this checks the most recent directory created by the launch script. If multiple rounds are running at once, use the full command printed at launch time to explicitly specify that round's directory:

~~~bash
bash experiments/normalization_followup/check.sh /scratch/sfeng51/SMNC_proj/CausalClosure/results/your_round_directory
~~~

Status meanings:

- RUNNING: the current stage recorded in the status file; the check script also verifies on the same host whether the process still exists, to avoid mistaking a leftover state from an interrupted run for one still running.
- COMPLETE: all steps succeeded, and DONE is written only after the summary and the results package have been generated.
- COMPLETE_WITH_FAILURES: some validation candidates failed, but there are qualifying candidates and complete selected-test results; the failure information still needs to be analyzed together with the results.
- FAILED / INTERRUPTED: cannot be treated as success. The reason for the error is kept in the status; a failed selected test is never partially averaged in.

To see the tail of the log:

~~~bash
run_dir=$(cat results/normalization_followup_latest.txt)
tail -n 80 "$run_dir/run.log"
~~~

There's no need to keep tail open continuously, and there is no automatic monitoring or notification task.

## 3. What to send the assistant once it's done

Once the check script clearly shows "finished," just send the send_to_assistant.tar.gz file inside that directory. It contains the configuration, selected parameters, summary, per-seed results, long/short cycle recovery, gradient diagnostics, failure records, and a code snapshot; the large raw data and fitted parameters remain on the server and are not included in the small results package.

If sending the archive isn't convenient, paste REPORT.md, summary.csv, and paired_intervals.csv first. If it failed, send STATUS.json and the last 80 lines of run.log.

## Experiment setup

Formal configuration: 3 new validation seeds, 8 new test seeds; the test data is generated only after the validation configuration is locked in. A closure weight of 0 is allowed, and whether the selected parameter hits the grid's upper bound is recorded. The first group tests an 8-variable chain graph/sparse DAG at two strength levels, 0.4/0.1; the second group is a restricted candidate-cycle mechanism diagnostic with 28 variables, in chain blocks of 4/8/16 nodes. The second group constructs the candidate set from the true structure, so it cannot be directly interpreted as a general causal-discovery result.

The main metric is independent-test directed F1, supplemented by AP, SHD, DAG fraction, and collapse rate. The baseline, raw, normalized, and the corresponding controls are all kept. Delayed and gradual activation are used together as one combined strategy in this round; dynamic-norm matching is a gradient control rather than a fixed objective function, and all controls have objective-value-based early stopping disabled.

See PROTOCOL.md for details.

## Optional: check the code pipeline yourself

The following is a short self-check, not a formal experiment:

~~~bash
python -B experiments/normalization_followup/run.py --self-test
bash experiments/normalization_followup/launch.sh 2 --smoke
~~~

Smoke mode uses only 18 nominal updates per fit, and the results are explicitly labeled as a pipeline test, not for scientific conclusions. It also updates the "most recent run" pointer; for formal experiments, keep the directory printed at launch time.

The result directory also keeps data/, validation_warm/, validation/, test_warm/, test/, source/. Each fit saves fit.npz, trace.json, and metrics.json, to make it easier to locate numerical issues afterward. The script refuses to overwrite a result directory that already has a manifest; after an interruption, a new directory is needed to rerun, so old partial results are never mixed into a new experiment.
