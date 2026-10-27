# Weight-Search Boundary Check



Trigger: before looking at the independent test scores, we found that both raw and normalized for the chain graph achieved their best validation AP at the upper bound of the original tuning grid, 10. So we added weights 100 and 1000 using only the original validation seeds. The main experiment's configuration and results remain separately preserved.



|Method|Originally selected weight|Weight after extension|Validation AP after extension|
|---|---:|---:|---:|
|closure_raw|10.0|1000.0|0.63058|
|smnc|10.0|10.0|0.64326|



48 new validation fits added; 32 new independent-test fits added; 0 recorded failures.

Is the extended selection still at the upper bound of 1000: True.



## Chain-graph test results after extended selection



|Strength|No extra closure term AP|raw AP|normalized AP|normalized F1 (validation threshold)|
|---|---:|---:|---:|---:|
|0.8|1.0000|1.0000|1.0000|1.0000|
|0.4|0.8897|0.8074|0.8283|0.8500|
|0.2|0.4470|0.4119|0.4226|0.5714|
|0.1|0.4288|0.4433|0.4175|0.0000|



## Paired summary



|Scope|Comparison|AP difference|95% seed-paired interval|
|---|---|---:|---|
|all|norm_minus_raw|+0.00465|[-0.01828, +0.02503]|
|all|norm_minus_baseline|-0.00941|[-0.03034, +0.00833]|
|chain|norm_minus_raw|+0.00146|[-0.04953, +0.04725]|
|chain|norm_minus_baseline|-0.02426|[-0.06161, +0.00966]|



"all" is the equal-weight average over the four strength levels for both the chain graph and the original sparse DAG; "chain" aggregates only the chain graph. Intervals resample over the eight independent test seeds, are conditioned on the validation-set selection, and do not include tuning uncertainty.

This is a secondary sensitivity analysis triggered by hitting the validation grid boundary, and it does not replace the pre-specified main comparison. Test performance was not used to pick weights; if the configuration changes, only the corresponding additional fits are run, and the rest of the data and results are reused.

For the new configuration with the extended raw weight, four additional 90000-update checks were run, following the pre-specified strengths of 0.4 and 0.1 and seeds 200 and 201; see extended_budget_comparison.csv for the detailed paired results. This check uses only two seeds and is meant to diagnose sensitivity to the optimization budget.



![Extended validation weight curve](extended_validation_weights.png)



## Extended-configuration long-training check



|Strength|Comparison|AP difference at 30000 updates|AP difference at 90000 updates|
|---|---|---:|---:|
|0.4|norm_minus_raw|+0.07027|+0.07000|
|0.4|norm_minus_baseline|+0.00000|+0.00000|
|0.1|norm_minus_raw|-0.43023|-0.43820|
|0.1|norm_minus_baseline|-0.43402|-0.44198|
