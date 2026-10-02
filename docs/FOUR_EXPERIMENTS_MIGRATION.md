# Four experiment directories restored to the outer workspace

Copied from the local CausalClosure backup into SMNC_proj on 2026-10-02:

- experiments/normalization_continuous/
- experiments/normalization_followup/
- experiments/partial_observation/
- experiments/recovery_trajectories/

All matching result directories and sibling logs were copied into results/ under their original names. Existing identical files were retained; there were no conflicting files. The source backup was retained. The TSV manifest records every copied file and its SHA-256.

GitHub contains experiment code and readable result artifacts, including available metrics, configurations, summaries, verification records, reports and figures. Raw data, fitted matrices, model weights, training traces, logs, caches and archives remain local. Smoke tests, incomplete runs and failed runs retain their original names/status; their inclusion is not a claim of scientific validity or successful completion. The manifest also lists local-only artifacts.

Source files and historical records were copied unchanged to preserve provenance. Some historical documentation, manifests and scripts refer to the old absolute CausalClosure path. These paths have not been rewritten, and the backup has not been deleted. Review the input/output paths before rerunning historical experiments. This migration did not rerun training.
