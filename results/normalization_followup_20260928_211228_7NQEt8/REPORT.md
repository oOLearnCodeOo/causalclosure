# Normalization follow-up results

Primary endpoint: warmup_macro normalized-warm minus raw-warm directed F1, using validation-selected thresholds.

All selected test fits succeeded. Shared data and delayed-branch parameter hashes verified.

The candidate-mask cycle experiment uses oracle structural information and is a mechanism diagnostic, not an unrestricted causal-discovery benchmark.

Zero closure weight is allowed. raw_matched uses the normalized-selected alpha; only its threshold is separately selected. The matching ratio is detached and recalculated at the raw trajectory state.

Intervals resample independent test seeds and condition on validation-selected settings; per-case intervals are exploratory and have no multiple-comparison adjustment.

Reported updates include common-prefix updates and failed-retry updates. Immediate/delayed paths share the same nominal total budget. Delayed activation is half strength at stage 2 and full strength thereafter.

|Case|Arm|Alpha|F1|AP|SHD|DAG rate|Collapsed|Upper grid boundary|
|---|---|---:|---:|---:|---:|---:|---:|---|
|warm_chain_0.4|baseline|0|0.9107|0.8786|1.25|1.000|0/8|False|
|warm_chain_0.4|raw_immediate|1|0.9107|0.8786|1.25|1.000|0/8|False|
|warm_chain_0.4|norm_immediate|0.1|0.9107|0.8786|1.25|1.000|0/8|False|
|warm_chain_0.4|raw_warm|1|0.9107|0.8786|1.25|1.000|0/8|False|
|warm_chain_0.4|norm_warm|0.1|0.9107|0.8786|1.25|1.000|0/8|False|
|warm_chain_0.1|baseline|0|0.4939|0.4555|7.50|1.000|0/8|False|
|warm_chain_0.1|raw_immediate|0|0.4939|0.4555|7.50|1.000|0/8|False|
|warm_chain_0.1|norm_immediate|0|0.4939|0.4555|7.50|1.000|0/8|False|
|warm_chain_0.1|raw_warm|0|0.4939|0.4555|7.50|1.000|0/8|False|
|warm_chain_0.1|norm_warm|0|0.4939|0.4555|7.50|1.000|0/8|False|
|warm_sparse_dag_0.4|baseline|0|0.8936|0.9097|2.50|1.000|0/8|False|
|warm_sparse_dag_0.4|raw_immediate|0|0.8936|0.9097|2.50|1.000|0/8|False|
|warm_sparse_dag_0.4|norm_immediate|10|0.8936|0.9094|2.50|1.000|0/8|False|
|warm_sparse_dag_0.4|raw_warm|0|0.8936|0.9097|2.50|1.000|0/8|False|
|warm_sparse_dag_0.4|norm_warm|10|0.8936|0.9137|2.50|1.000|0/8|False|
|warm_sparse_dag_0.1|baseline|0|0.6354|0.5874|8.88|1.000|0/8|False|
|warm_sparse_dag_0.1|raw_immediate|0|0.6354|0.5874|8.88|1.000|0/8|False|
|warm_sparse_dag_0.1|norm_immediate|0|0.6354|0.5874|8.88|1.000|0/8|False|
|warm_sparse_dag_0.1|raw_warm|0|0.6354|0.5874|8.88|1.000|0/8|False|
|warm_sparse_dag_0.1|norm_warm|0|0.6354|0.5874|8.88|1.000|0/8|False|
|cycles_mixed|baseline|0|0.9975|1.0000|0.12|0.875|0/8|False|
|cycles_mixed|raw_warm|0|0.9975|1.0000|0.12|0.875|0/8|False|
|cycles_mixed|norm_warm|0|0.9975|1.0000|0.12|0.875|0/8|False|
|cycles_mixed|raw_matched_warm|0|0.9975|1.0000|0.12|0.875|0/8|False|
|cycles_single16|baseline|0|0.9853|1.0000|0.75|0.250|0/8|False|
|cycles_single16|raw_warm|0|0.9853|1.0000|0.75|0.250|0/8|False|
|cycles_single16|norm_warm|0|0.9853|1.0000|0.75|0.250|0/8|False|
|cycles_single16|raw_matched_warm|0|0.9853|1.0000|0.75|0.250|0/8|False|



## Primary paired result

Mean F1 difference +0.00000; paired 95% interval [-0.00781, +0.00781].



Upper-bound selections indicate an unresolved weight-search boundary, not an optimal hyperparameter. A zero-weight selection means validation preferred the baseline for that arm.

Send send_to_assistant.tar.gz after STATUS.json reports COMPLETE or COMPLETE_WITH_FAILURES. If FAILED/INTERRUPTED, send STATUS.json and the last 80 log lines.
