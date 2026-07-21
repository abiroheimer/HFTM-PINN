## IMPORTANT -- architecture fix (read this first if you already ran the pipeline once)

Your first full run on the real dataset showed the flagship PINN badly
underperforming RANS and TBNN (overall R^2 = 0.156 vs RANS 0.415, TBNN
0.687). This was a representational bug, not a training bug: an MLP that
maps rotation-invariant scalars straight to raw stress components is
mathematically underdetermined (two flow states with identical invariants
can require opposite-sign stress components -- see
`paper/architecture_fix_note.md` for the worked numerical proof). Scripts
`03_train_pinn.py`, `08_tau23.py`, `10_uncertainty.py`, `12_cost.py`, and
`13_shap.py` have been updated to use a tensor-basis reconstruction head
(same trunk architecture, same physics/realizability loss, same CLI, same
artifact names -- nothing else changes). **You must rerun the pipeline
from step 03 onward** (`python run_all.py --from-step 03`) to get corrected
numbers; steps 00-02 (data validation, case table, feature/invariance
check) do not need to be rerun. Ablation conditions A-D (`04_ablation.py`)
are intentionally left untouched -- they document the failure mode and
motivate the fix; discuss this in the paper per
`paper/architecture_fix_note.md`.

# Paper-revision checklist

Every item from the master prompt (Tasks 1-15) and the faculty review,
mapped to the file that produces it. AUTO = produced by the pipeline;
MANUAL = you must do it yourself (usually: paste text / fill a number).

## Master-prompt tasks

| # | Item | Produced by | Deliverable | Status |
|---|------|-------------|-------------|--------|
| 1 | Dataset & case table, split lists | scripts/01 | tables/case_table.*, flow_type_summary, fig0 | AUTO (fix unparsed Re by hand) |
| 2 | Invariant features + meanings + invariance check | scripts/02 | tables/feature_summary, invariance_check.csv | AUTO |
| 3 | Architecture & hyperparameter documentation | scripts/03 | tables/model_summary.txt, hyperparameters.json | AUTO |
| 4 | Ablation study (4 conditions) | scripts/04 | tables/ablation_r2.*, fig6 | AUTO |
| 5 | TBNN baseline | scripts/05 | tables/tbnn_vs_pinn_r2.*, artifacts/tbnn.npz | AUTO |
| 6 | RF + XGBoost baselines | scripts/06 | tables/all_models_r2.*, artifacts/trees.npz | AUTO |
| 7 | Realizability violation rates | scripts/07 | tables/realizability_violations.*, fig7 | AUTO |
| 8 | tau_23 failure analysis + 10x reweight | scripts/08 | tables/tau23_stats, tau23_reweight_r2, paper/tau23_finding.md | AUTO |
| 9 | Per-case R^2 breakdown | scripts/09 | tables/per_case_r2_*, per_case_mean_std, fig8 | AUTO |
| 10 | MC-Dropout uncertainty + coverage | scripts/10 | tables/uq_coverage.*, artifacts/uq.npz, fig12 | AUTO |
| 11 | All figures, 300 dpi | scripts/11 (+01,+13) | outputs/figures/fig0..fig13 | AUTO |
| 12 | Computational cost table | scripts/12 | tables/computational_cost.* | AUTO + MANUAL ([FILL] RANS/DNS rows) |
| 13 | SHAP feature importance | scripts/13 | fig10, tables/shap_importance, paper/shap_finding.md | AUTO |
| 14 | Limitations section | written | paper/limitations.md | MANUAL (paste, fill 2 numbers) |
| 15 | Abstract + contributions | written | paper/abstract_contributions.md | MANUAL (paste, fill [XX]%) |

## Faculty-review items

| Item | Where it is answered | Status |
|------|----------------------|--------|
| Exact architecture, init, optimizer, schedule, loss weights | tables/model_summary.txt + hyperparameters.json + config.py | AUTO |
| How hyperparameters were chosen | hyperparameters.json (procedure text) + scripts/tune_grid.py | AUTO (optionally run the grid) |
| Train/test split justification (leakage) | paper/split_justification.md (scripts/01) | AUTO -> paste |
| Comparison with Wu et al. 2018 style approach | RF on invariant features = scripts/06; cite Wu 2018 when describing it | AUTO + MANUAL (add citation + 2 sentences in Related Work) |
| Comparison with TBNN (Ling 2016) + positioning in lit review | scripts/05 + paper/invariance_statement.md caveat paragraph | AUTO + MANUAL (lit-review paragraph) |
| Galilean/rotational invariance statement | paper/invariance_statement.md + invariance_check.csv number | AUTO -> paste |
| Reynolds-number coverage analysis | fig0_reynolds_coverage.png + flow_type_summary | AUTO |
| OOD generalization (unseen geometry) | `python scripts/03_train_pinn.py --split ood --tag pinn_ood` then compare tables/pinn_ood_vs_rans_r2 vs pinn_vs_rans_r2 | AUTO (one extra command) |
| Realizability enforcement evidence | tables/realizability_violations + ablation C vs D | AUTO |
| Uncertainty quantification | tables/uq_coverage + fig12 | AUTO |
| Reproducibility statement | paper/reproducibility_statement.md | MANUAL (fill hardware/versions/URL) |
| A POSTERIORI evaluation (inject stresses into OpenFOAM) | NOT in this repo | MANUAL -- major task. Honest option: state as future work in limitations.md (already written). Doing it for real means exporting predictions per case and running a frozen-stress OpenFOAM simpleFoam variant; budget 1-2 weeks. |

## Numbers you must paste into the paper after the FULL run

1. Abstract [XX]% realizability numbers <- tables/realizability_violations ("Any violation": RANS row and PINN row).
2. Invariance max relative change <- printed by scripts/02 / invariance_check.csv.
3. Limitations: tau_23 R^2 and +/-2-sigma coverage <- tables/tau23_reweight_r2, uq_coverage.
4. Computational cost [FILL] rows <- cite McConkey 2021 or your own solver logs.
5. Reproducibility: hardware, package versions, GitHub URL, training minutes.
6. If any case's Re failed to parse in case_table.csv, correct it from the dataset paper.

## Order of operations (real data)

```
python scripts/00_validate_data.py      # schema check
python run_all.py                       # everything (GPU strongly advised)
python scripts/03_train_pinn.py --split ood --tag pinn_ood   # OOD experiment
```
