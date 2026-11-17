# v2 text features — results (CV only, training 8,396 runs / 2,100 groups)
Plan sha 946c3df9…. Text descriptors come from training_task_inputs.json. Hyperparameters and folds are the same as v1.

| Features | M1 MAE | RMSE | Bias | Tail MAE | Tail bias | Cross-conformal run cov | Group cov | Mean budget | Tail cov | Cap cov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F1 (v1) | 471.7 | 1,827.8 | −126.1 | 2,066.0 | −1,608.6 | 0.946 | 0.900 | 2,774 | 0.881 | 0.814 |
| F2 (+text) | 395.6 | 1,734.1 | −100.2 | 1,835.9 | −1,218.0 | 0.946 | 0.900 | 2,665 | 0.876 | 0.811 |

B0 median-cell MAE: 656.5. By the advance decision rule, F2 is preferred: lower MAE with no coverage loss.
F2 per-family MAE: classification 54, extraction 40, grounded QA 34, ideation 415, math 637, tabular 720, coding 748, summarization 734 (F1: 1,107).
Excluding 7B math (all of which hit the cap because of the schema bug): F2 MAE 339.6. Budget coverage of the remaining 212-ish capped runs is only about 0.35.
A held-out evaluation of F2 needs calibration-partition task text, which is not exported yet.
