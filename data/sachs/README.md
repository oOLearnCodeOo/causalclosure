# Sachs order cues

Notebook: `../../notebooks/sachs.ipynb`. Run cells from top to bottom in Jupyter with NumPy, pandas, SciPy and IPython installed. The notebook locates `data/sachs/Data Files` from the current directory or its ancestors; launch Jupyter from the project root or `notebooks/`.

Copied from `/scratch/sfeng51/uncertainty_proj/Reachability_Continuous/data_experiment/sachs`. CSV files were copied unchanged, including 14 condition datasets, `Ground_Truth_17edge.csv`, and all 20 generated cue/statistics CSVs in `Data Files/order_cue_sanity_check_17edge/`. The original `Ground_Truth.csv` and data description are included separately. Use `Data Files/Ground_Truth_17edge.csv` for the 17-edge evaluation.

- Data-derived 12: `balanced_12_O.csv`, `balanced_12_M.csv`; cue list: `balanced_12_pairwise_reachability_cues.csv`.
- Data + oracle closure: `O_data_plus_oracle_order.csv`, `M_data_plus_oracle_order.csv`; cue list: `data_plus_oracle_order_17edge.csv`.
- Additional oracle cues: `O_oracle_order_extra.csv`, `M_oracle_order_extra.csv`.

O stores reachability labels; M selects supervised entries. Balanced-12 has 12 positive and 12 reverse-exclusion entries. Data + oracle has 22 positive and 22 reverse-exclusion entries. Running the notebook overwrites generated CSVs in this local directory.

The experiment runners still have historical default data paths. To use this copy, explicitly pass `--sachs-root data/sachs`; for the nonlinear 17-edge experiment also pass `--gt-path "data/sachs/Data Files/Ground_Truth_17edge.csv"`, and supply the desired local O/M files using the runner's order CSV arguments.
