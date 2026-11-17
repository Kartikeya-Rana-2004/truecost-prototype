# TrueCost tail / upper-budget analysis v1 — results

Plan: PLAN.md (sha256 518dfda3…, frozen before fitting). Script: run_analysis.py. Raw outputs: results_cv.json, results_eval.json, oof_training.csv, predictions_calibration_partition.csv.
Features (pre-execution only): family, source_id, size_band, model, initial_input_tokens. All errors are in tokens; bias = prediction − actual.

## Caveat that affects every number below
At temperature 0, seeds 440 and 441 produced identical totals for 100% of task×model pairs, in both training (4,198 pairs) and evaluation. Each task therefore has 2 distinct outcomes (one per model), not 4. Run-level n double-counts identical observations, so group-level counts are the honest sample sizes.

## 1. Grouped 5-fold CV — training partition (8,396 runs, 2,100 groups)
Tail = actual ≥ P90 (5,241 tokens), n=842.

| Model | MAE | RMSE | Bias | Tail MAE | Tail bias |
|---|---:|---:|---:|---:|---:|
| B0 median per family×model | 658.6 | 2,061.6 | −132.9 | 2,676.8 | −2,676.5 |
| M1 gradient boosting, log target | 471.7 | 1,827.8 | −126.1 | 2,066.0 | −1,608.6 |
| M2 gradient boosting, q=0.90 | 820.4 | 2,170.7 | +538.4 | 2,150.2 | −116.7 |

Conformal factor from training OOF group-max log residuals at 90%: ×1.656. Per-family factors range from ×1.22 (classification) to ×2.38 (coding).

## 2. Held-out evaluation — calibration partition, run once (1,800 runs, 450 groups)
Tail = actual ≥ P90 (5,499 tokens), n=180. The tail is 116 summarization and 48 math runs, 122 from 7B and 58 from 14B, and 64 of them hit the request cap.

Point forecasts:

| Model | MAE [95% group-bootstrap CI] | RMSE | Bias | Share under | Tail MAE | Tail bias |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 634.2 [537, 743] | 1,533.6 | −184.6 | 0.54 | 2,693.8 | −2,693.8 |
| M1 | 479.9 [399, 571] | 1,303.1 | −131.1 | 0.46 | 2,032.2 | −1,781.8 |
| M2 (q=0.90) | 816.5 | 1,657.1 | +596.3 | 0.14 | 1,502.3 | −89.1 |

M1 MAE by model: 14B 279, 7B 681. By family: classification 80, extraction 73, grounded QA 86, ideation 457, math 644, coding 862, summarization 888, tabular 986.

Upper budgets (target 90% group coverage):

| Budget | Run coverage | Group coverage | Mean budget | Mean shortfall | Max shortfall | Tail run coverage | Request-cap run coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| U1: M1 × 1.656 (primary) | 0.942 [0.927, 0.958] | 0.898 [0.876, 0.920] | 2,860 | 108.8 | 21,917 | 0.867 | 0.78 |
| U2: M1 × per-family factor | 0.922 [0.900, 0.943] | 0.882 | 2,803 | 84.8 | 21,738 | 0.744 | 0.80 |
| U3: M2 raw quantile | 0.861 | 0.791 | 2,455 | 110.1 | 11,500 | 0.567 | 0.67 |

U1 run coverage by family: classification 0.97, extraction 0.98, grounded QA 0.99, summarization 1.00, math 0.94, coding 0.92, tabular 0.83, ideation 0.82. U2 evens this out to 0.87–0.95.

## Interpretation
- The log-target model cuts tail underprediction from about 2,700 to about 1,800 tokens versus the baseline, but point forecasts remain unsafe as ceilings. 46% of runs are underestimated, and the tail is underestimated by about 1,780 tokens on average.
- The primary calibrated budget (U1) reached its 90% group-coverage target on held-out groups (0.898), with 94.2% run coverage, at a mean budget of 2,860 tokens versus a mean actual of about 1,800. Coverage is lower for runs that hit the request cap (0.78), for the high tail (0.87), and for tabular and ideation (≈0.82).
- Per-family calibration (U2) gives more even coverage across families at a slightly lower mean budget, but worse tail coverage.
- An uncalibrated quantile model undercovers (0.86 runs / 0.79 groups against a 0.90 target), which shows why calibration is needed.
- Remaining errors concentrate in 7B, summarization, math and request-cap runs. Pre-execution features cannot see whether a run will loop until the cap, which motivates staged forecasting from observed prefixes.

## Limits
- The calibration partition was used earlier for V1 model selection, so this is a held-out development check, not an untouched final test.
- The features are narrower than the earlier length_forest_log run (CV MAE 395.8 in the draft), which had task-text features from ml_feature_provenance/training_task_inputs.json that are not in this export.
- Marginal coverage does not guarantee per-family or per-tail coverage.
- Results apply to these eight task families, two Qwen2.5-Coder 4-bit configurations, and a 6-request, 16K-context controller.
