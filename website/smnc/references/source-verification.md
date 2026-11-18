# Sources for the website

The paper gives the method, numerical protocol, and experimental results. The website uses repository snapshot `3626f585958755019b36df5e86da7380f98a6b98` for the code and experiment links. [Manuscript](https://arxiv.org/html/2611.10860v1) · [Repository snapshot](https://github.com/oOLearnCodeOo/causalclosure/tree/3626f585958755019b36df5e86da7380f98a6b98)

| Website section | Evidence |
| --- | --- |
| Walk counts, positive-length closure and soft multi-hop propagation | Paper §3.1, Theorem 3.1, Figure 7 and Appendix C.2 |
| Normalization and cycle supervision | Paper §3, including the normalization and readout equations |
| Explicit linear gates and nonlinear induced gates | Paper §3.1–3.3 and the nonlinear implementation appendix |
| Linear and nonlinear Gaussian benchmarks | Manuscript table labeled `tab:main_raw_d100_summary` in the [paper source](https://github.com/oOLearnCodeOo/causalclosure/blob/3626f585958755019b36df5e86da7380f98a6b98/papers/neurips2026/nips2026_merge_revised.tex) |
| Sachs edge recovery | [Sachs ablation table](https://github.com/oOLearnCodeOo/causalclosure/blob/3626f585958755019b36df5e86da7380f98a6b98/papers/neurips2026/images/tables_sachs_ablation.tex) |
| 16-edge cycle optimization replay | [Recorded optimization trajectories](https://github.com/oOLearnCodeOo/causalclosure/blob/3626f585958755019b36df5e86da7380f98a6b98/results/long_cycle_edge_contrast_ref4_fixed/trajectories.csv) |

The graph in the walkthrough is a four-node teaching example. Its arithmetic is worked out in [the derivation](walk-sum-to-smnc.md). The replay uses recorded values for the closing edge and the mean of the other 15 edges. The synthetic tables report means and sample standard deviations across five datasets. The Sachs table reports the cue configurations for the single-seed protocol described in the paper.
