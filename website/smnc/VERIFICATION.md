# Source and validation record

## Source snapshot

Repository: `oOLearnCodeOo/causalclosure` (private; authenticated read/write permission confirmed).
Main revision checked: `3626f585958755019b36df5e86da7380f98a6b98`.
Verification date: 2026-11-09 (America/Phoenix).

Authoritative manuscript: `papers/neurips2026/nips2026_merge_revised.tex`, blob `244aeda2893f8b35bfe2b39a1efe48969883c5be`.
Additional sources checked: manuscript README; `appendices/smnc_pseudocode.tex` (blob `db55caf9b24223762cd67d401a856f9434c6d1d7`); `images/tables_sachs_ablation.tex` (blob `a4dfca698bbbfb8d97b43043cef5b20c5a7d584d`); `figure_src/fig_bias_overview.py` (figure semantics and qualification notes).

## Claim mapping

| Website content | Manuscript source |
| --- | --- |
| Authors/title | Title and author blocks |
| G = sigmoid(Z/tau_g), W_f = beta tanh(M), A = W_f elementwise G | `eq:A_WG`, bounded factorization |
| Hard and soft dyadic recurrence, log G with -infinity diagonal | `eq:smnc-hard-recursion`, `eq:smnc-soft-recursion` |
| Divide by 2^(gamma k), singleton versus smooth scale readout | `eq:smnc-normalized-scale`, `eq:smnc-readout-soft` |
| Margin-like score, not calibrated reachability probability | Paragraph immediately after the readout equation |
| Joint fit/sparsity/barrier/closure objective | `eq:dagma-barrier`, `eq:wg-dagma-obj` and training pseudocode |
| Linear final-scale / nonlinear soft all-scale distinction | Benchmark protocol and nonlinear induced-structure appendix |
| Synthetic means and SDs | `tab:main_raw_d100_summary`, all five ER rows, both models, both metrics |
| Sachs 24/14/14/10/6 and F1 values | `images/tables_sachs_ablation.tex` |
| Sachs seed, pooling, reference-filtered cues and comparison limitations | `sec:sachs`, `app:sachs_order_cues` |

All diagrams are original SVG teaching schematics checked against the equations, not copied paper plots. Result bars are generated from the manuscript table; whiskers use its sample SD. A public PDF was not found in the tracked paper directory. The manuscript source is linked honestly; no nonexistent PDF URL or conference acceptance status is asserted.

## Scientific distinctions retained

- The explicit M/Z factorization describes the linear bounded-WG solver. The nonlinear model induces G from decoder weights.
- The explorer implements exact hard max-plus on a sparse four-node toy graph, not the finite-temperature training head.
- The soft scan still aggregates walks and can exhibit multiplicity; the strongest-path statement is only exact in the hard limit.
- Normalization is by scale budget, not by the actual length of each winning path.
- Gradient arguments are local, with implementation and temperature qualifications; they are not global convergence guarantees.
- Thresholding A is the pseudocode's output. A DAG validity check is advised rather than inventing a guaranteed projection step.
- RAW results are cue-free and unstandardized; baseline settings are unmatched. TOPK is not presented as RAW.
- Sachs is single-seed and oracle-assisted through reference filtering; the first row is an internal backbone, not an official DAGMA baseline.

## Validation

- JavaScript syntax checked with Node.
- Browser interactions checked: step switching, finite diagonal evidence at four hops, removal of cycle edge, linear/nonlinear result table switching.
- Desktop width 1280 and phone width 390 checked for page-level horizontal overflow.
- Local static server successfully served index, stylesheet and script.
- Numeric cells automatically compared against the manuscript table (40 mean/SD pairs).
- Teaching closure checked on a chain and a four-cycle; gate/magnitude factorization checked numerically.
- No full training experiments rerun; no public deployment performed. Workflow is supplied as an inactive example.

## Nonlinear walkthrough update

Added an explicit Linear / Nonlinear method selector. The nonlinear six-step flow follows the induced-structure appendix: neural mechanisms → first-layer norms → a/(a+c) → dyadic closure → normalized all-scale readout → decoder training and thresholded strengths. The independently parameterized M/Z demo remains linear-only. The nonlinear slider demonstrates the ratio mapping with illustrative a and c, not experimental settings.
