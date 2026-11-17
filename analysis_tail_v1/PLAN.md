# TrueCost tail / upper-budget analysis v1 — frozen plan
Written 2026-11-08, before any model was fit or any calibration-partition outcome was viewed.

Data: `evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv`
(sha256 1af58909…, 10,196 complete runs). The confirmation partition is not used.

## Facts established on the training partition only
- Seeds 440 and 441 give identical total_tokens for 100% of 4,198 task×model pairs (temperature 0).
  Effective replication is therefore 1 per task×model, and seeds are not counted as independent.
- `source_bearing_input_tokens` varies within a task across models, so it is post-execution and excluded.
- `initial_input_tokens` is constant within a task, so it is pre-execution and allowed.

## Features (pre-execution only)
family, source_id, size_band (ordinal), model, initial_input_tokens.
Excluded: requests, termination, max_request_input_tokens, source_bearing_input_tokens, output/quality fields, seed, complexity (all "unrated").

## Target
total_tokens (sum of reported input+output tokens over all requests in the attempt).

## Splits
- Development: training partition (8,396 runs, 2,100 groups). Five-fold GroupKFold by group_id; folds fixed by sorted group hash.
- Evaluation, run once: calibration partition (1,800 runs, 450 groups). Note: earlier V1 work selected a model using this partition, so it is a held-out development check, not an untouched final test.

## Models
- B0: median total_tokens per (family, model) cell.
- M1: HistGradientBoostingRegressor on log1p(target); prediction expm1.
- M2: HistGradientBoostingRegressor, quantile loss, q=0.90, raw target.
Fixed hyperparameters (no tuning): max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, random_state=440. Categoricals are native-categorical.

## Upper budget (target 90% group-level coverage)
- U1 (primary): M1 × exp(q̂). The score per group is the max over its runs of log(actual) − log(pred), taken from training out-of-fold predictions. q̂ is the ⌈(n+1)·0.9⌉-th smallest of the n=2,100 group scores. M1 is then refit on all training data and the factor applied to calibration-partition predictions.
- U2 (secondary): the same, Mondrian by family (a separate q̂ per family).
- U3 (secondary): raw M2 quantile prediction, uncalibrated.

## Metrics
Point: MAE, RMSE, median AE, bias (pred − actual), share underestimated.
Budget: run coverage, group coverage (all runs of a group covered), mean budget, mean shortfall, max shortfall.
All metrics are reported overall, per family, per model, and on the tail.
Tail = runs with actual total ≥ the 90th percentile of actual totals in the same evaluation set. Tail is also reported for request_limit vs completed terminations.
The group bootstrap 95% CI (2,000 resamples over groups, seed 440) is reported for MAE and coverage on the evaluation set.

## Claims rule
Results are descriptive for these task families, the two Qwen2.5-Coder configurations and this bounded controller. Marginal conformal coverage does not imply per-family coverage, so per-family coverage is reported as observed.
