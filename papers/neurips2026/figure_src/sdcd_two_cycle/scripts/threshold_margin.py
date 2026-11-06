"""Final short closing gate vs removal threshold for SDCD const-weight SGD runs (paper protocol)."""
import pandas as pd
A = pd.read_csv("all_runs.csv")
c = A[(A.method == "sdcd") & (A.schedule == "const") & (A.optimizer == "sgd")]
rows = []
for mu, g in c.groupby("mu_max"):
    r = {"mu": mu}
    for dlt in (0.1, 0.05, 0.01):
        r[f"n_L_short_q_below_{dlt}"] = int((g.final_short_q < dlt).sum())
    r["max_final_short_q"] = g.final_short_q.max(); r["min_long_path_retention"] = g.long_path_retention.min()
    r["max_extra_removed"] = int(g.extra_path_edges_removed.max())
    rows.append(r)
out = pd.DataFrame(rows); out.to_csv("threshold_margin.csv", index=False); print(out.to_string(index=False))
