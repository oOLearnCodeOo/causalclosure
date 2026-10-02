# SMNC results snapshot

This snapshot publishes selected source files and scalar result/configuration files from the outer SMNC_proj workspace. The local CausalClosure backup was neither read nor copied. Existing remote files are retained.

See upload_snapshot_20261002.json for observed status counts and upload_manifest_20261002.tsv for exact uploaded file hashes. Counts labelled recorded come from historical metrics without an explicit status field. Only successful or historical recorded metrics are included. Running/failed metrics, datasets, model matrices, weights, training traces, logs and caches are excluded. Some batches remain incomplete; this is not a claim of full-batch completion. Aggregate summaries are omitted when an explicit incomplete status was observed.

Absolute paths in historical configs describe the original server environment. Dataset files are not included; generation scripts are under data_generation/. No training configuration was changed for this publication.
