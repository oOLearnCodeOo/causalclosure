# SDCD manuscript revision notes — Shuai initial revision

**Status:** Draft text for the SMNC manuscript. **This Markdown note is archived in GitHub only; it has not been pushed to Overleaf.** The historical SDCD runners, training, predictions, and manuscript numerical results are intentionally unchanged.

**Scope:** Appendix D.2 (experimental protocols), Table 10, the Section 4.3 evaluation description, the SDCD TOPK table note, and any reproducibility-checklist claim that SDCD configuration was unavailable.

## 1. What is verified

The historical SDCD source has been recovered in this directory. The 51 upstream Python files match the content of the official SDCD repository at commit [909feb3](https://github.com/azizilab/sdcd/tree/909feb3a446bf923e1d002e5781a4c979d177cf7). This is a **source-content match**, not proof that the execution-time Git HEAD was recorded.

The recovered archive contains 61 experiment conditions, five generated datasets per condition, and two SEM families (610 runs). The archived per-run metrics and metadata for the 60 runs at dimension 100 reproduce the 36 SDCD mean/sample-standard-deviation table cells in Tables 7–9. The full model result.pt files and synthetic inputs remain on the server; they were **not** included as binary GitHub artifacts. See [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md), [d100_records.json](audit/d100_records.json), and [d100_summary.csv](audit/d100_summary.csv).

### Historical training configuration

| Item | Linear | Nonlinear |
|---|---|---|
| Implementation | Official SDCD source, recovered source-content match to 909feb3 | Same |
| Input and precision | Unstandardized, float32 | Unstandardized, float32 |
| Sigmoid hidden architecture | One hidden layer, width 10 (default) | Two hidden layers, width 10 (explicit override) |
| Variance model | Neural (nn) | Neural (nn) |
| Stage-1 / stage-2 training overrides | None | None |
| Stage 1 | Up to 2,000 epochs; batch 256; Adam LR 0.002; alpha 0.01; beta 0.0002; prescreening threshold 0.2 | Same |
| Stage 2 | Up to 2,000 epochs; batch 256; Adam LR 0.001; alpha 0.0005; beta 0.005; 15 power iterations; output threshold 0.1 | Same |
| Spectral-penalty control | Linear gamma schedule, increment 0.005; freeze_gamma_at_dag=True, threshold 0.01 | Same |
| Validation and stopping | 20% validation split, validation check every 20 epochs, patience 10; stage-2 early stopping subject to gamma-freeze rule | Same |
| Other settings | No finetuning, Gumbel relaxation, warm start, or skipped prescreening/masking | Same |

Epoch counts are **upper bounds**, not necessarily actual completed epochs. The official trainer resets the random seed to 0 internally; the outer runner seed does not produce five independent optimizer initializations. The five repeats instead use different generated datasets.

The historical inputs were **not standardized**. This must be distinguished from the official SDCD observational benchmark script, which explicitly z-scores its simulated inputs before training. The full execution-time software/hardware environment has not been recovered.

### RAW versus TOPK: do not conflate three different outputs

- **Unthresholded continuous scores:** the array returned by get_adjacency_matrix(False) and archived as A_raw. Despite its variable name, this is **not** the paper RAW graph.
- **Paper RAW output:** get_adjacency_matrix(True), i.e. official threshold 0.1 followed by greedy DAG-preserving selection. The linear result metrics use the JSON key "threshold"; nonlinear metrics use the key "raw". Both represent this native thresholded output.
- **Historical paper TOPK output:** the custom topk_dag_from_scores(A_raw, k=s0), which ranks unthresholded scores, rejects edges creating cycles, and attempts to accept s0 edges. Crucially, the historical routine **does not stop at zero scores**, so it may promote zero-score candidates to binary edges and reintroduce edges outside the stage-1 screening mask.

Only the second operation is SDCD's **official** default readout. The third is a **custom, DAG-constrained, oracle-budget diagnostic**: it is neither an official SDCD API nor identical to the unconstrained global TOPK used by other methods. We can keep all existing results with transparent labeling; we must not assert that these TOPK columns apply exactly the same selection operation to every method.

The archived audit reports 4,706 zero-score insertions across 29 of the 60 dimension-100 runs. This is an archival audit finding, not a claim that the final training graphs are invalid. The original code and numerical tables remain unchanged in this documentation-only revision.

## 2. Proposed Appendix D.2 replacement (concise)

**Replace** the old SDCD sentences beginning "The SDCD configuration was not archived" and any inference of its setup based only on its numerical performance. The following is a proposed ready-to-paste LaTeX version. The markers identify **Shuai's initial revision** in the Overleaf source and do not appear in the rendered PDF.

~~~latex
%% ===== BEGIN: Shuai initial revision (SDCD protocol) =====

\paragraph{SDCD configuration.}
The recovered source matches official SDCD commit \texttt{909feb3}.
Both SEM families retained the implementation's default two-stage
optimization settings in float32: up to 2,000 epochs per stage, batch
size 256, Adam learning rates of 0.002 and 0.001, and validation-based
early stopping with a 20\% validation split. The linear experiments
used one sigmoid hidden layer of width 10; the nonlinear experiments
used two such layers. Both used unstandardized inputs, unlike the
official observational benchmark. The trainer internally resets its
seed to 0, so repetitions vary the generated dataset rather than the
optimizer seed.

\paragraph{SDCD readout and provenance.}
RAW uses the native thresholded, greedy DAG readout at threshold 0.1.
TOPK uses our archived custom DAG-constrained selection with oracle
budget $s_0$, including zero-score candidates when needed to fill the
budget. This can reintroduce prescreened-out edges and differs from
both the official thresholded output and unconstrained global TOPK; we
retain it as a method-specific oracle-budget diagnostic. Archived
per-run metrics reproduce the $d=100$ means and sample standard
deviations in Tables 7--9. The complete execution-time software and
hardware environment was not recovered.

%% ===== END: Shuai initial revision (SDCD protocol) =====
~~~

This text **does not** imply that all SDCD benchmark settings were the official paper's recommended observational protocol, nor that the execution-time environment can be reproduced bit-for-bit.

## 3. Associated manuscript edits (proposed, not applied)

### Table 10: SDCD row

| Field | Replacement |
|---|---|
| Steps used | Up to 2,000 epochs per stage (implementation default caps); validation-based early stopping |
| Precision | float32 |
| RAW column | Threshold 0.1 + greedy DAG readout |
| Notes | Official two-stage trainer and stage-wise default optimization parameters; linear one 10-unit hidden layer, nonlinear two 10-unit hidden layers; unstandardized inputs. Custom SDCD DAG-constrained TOPK described in D.2. |

Delete the earlier "SDCD configuration not archived" TODO. Do not equate 2,000 + 2,000 maximum epochs with a fixed training duration.

### Section 4.3 evaluation description

Proposed concise qualification (adapt to surrounding text; keep all current table values):

> RAW follows each method's stated postprocessing. TOPK is an oracle-edge-budget diagnostic using the true edge count \(s_0\). These diagnostics are not strictly postprocessing-matched: SDCD's archived TOPK uses a custom greedy DAG-constrained readout and can fill the edge budget with zero-score candidates (Appendix D.2). Consequently, its TOPK values should not be interpreted as a comparison under an identical ranking-only readout.

### Tables 7–9 captions and SDCD TOPK footnote

- For RAW, specify that SDCD uses its **native thresholded DAG-constrained output**, not plain scalar thresholding.
- For the TOPK table (Table 9 in the reviewed PDF), append a note such as:

> SDCD uses an archived custom DAG-constrained TOPK readout, including zero-score completion when needed to reach \(s_0\). This differs from unconstrained global TOPK; see Appendix D.2.

- If a compact marker is preferred, use SDCD with a dagger and a corresponding caption note. No values are changed.

### Reproducibility checklist

A statement that the SDCD **training configuration was not archived** is now out of date and should be removed. This does **not** make the entire experiment-reproducibility checklist item automatically "Yes": execution-time software/hardware versions and GitHub-hosted binary training outputs remain incomplete.

## 4. Editing decision and remaining limitations

**Decision for this revision:** No code edits, no SDCD retraining, no replacement of historical RAW/TOPK values. Instead, explicitly disclose what was actually computed. The recovered results support the existing table numbers under their **historical, method-specific** evaluation protocol.

**Optional future work, not part of this revision:** Re-evaluate the saved continuous A_raw matrices using (a) DAG-constrained TOPK restricted to positive scores and (b) unconstrained global TOPK, reporting those as separate diagnostics. Such additional numbers would require fresh metric computation and properly labeled tables, but **not necessarily retraining**.

**Overleaf status:** Not synchronized. This GitHub note is a proposal for the next manuscript edit; it is not evidence that the currently compiled Overleaf PDF has been updated.

## 5. Code and audit references

- [Recovered implementation and audit summary](BENCHMARK_PROTOCOL.md)
- [Linear benchmark runner](run_sdcd.py)
- [Nonlinear benchmark runner](run_sdcd_nonlinear.py)
- [Observational adapter and historical TOPK](sdcd_obs.py)
- [Official SDCD source within archive](sdcd/models/_sdcd.py)
- [Archived d=100 per-run metric records](audit/d100_records.json)
- [Archived d=100 sample-std summary](audit/d100_summary.csv)
- [Archived source hash manifest](audit/source_manifest.json)
- [Original upstream SDCD implementation](https://github.com/azizilab/sdcd/tree/909feb3a446bf923e1d002e5781a4c979d177cf7)
