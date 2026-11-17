# TrueCost staged remaining-token forecasting v3 — frozen plan
Written 2026-11-08 before fitting.

Data: requests.csv, built from the raw visible ledgers (10,196 runs, which reconcile 100% with the export) and joined to the training partition (8,396 runs, 2,100 groups) and the task-text features from v2. CV only.

## Forecast points
Stage k ∈ {1,…,5}: after request k has completed, for runs that have not terminated (requests > k). Runs that terminate at k need no forecast.
Target: remaining tokens R_k = T − C_k, where C_k is the cumulative input+output through request k.

## Features
- Pre-execution F2 (v2).
- Prefix, using requests ≤ k only: k, C_k, in_k, out_k, max output so far, input growth in_k − in_{k−1} (0 at k=1), share of requests so far with out ≥ 1,000.
- Nothing from requests > k is used. Termination and quality are excluded.

## Models (pooled over stages, k as a feature; v1 hyperparameters)
- P0 static: the F2 pre-execution OOF total prediction (v2), giving R̂ = max(T̂_F2 − C_k, 0).
- P1 staged: HGB on log1p(R_k).

## Evaluation
- Five-fold GroupKFold by group_id, with the same fold construction as v1/v2.
- Per stage: n, MAE of the remaining forecast, bias, and share underestimated.
- Upper budget for remaining tokens: per-stage cross-conformal factor (90%) on group-max log1p residuals from the other folds. Report run and group coverage and mean budget, per stage and for runs that end at the request cap.
- Also report AUC for P(run hits the request cap) from an HGB classifier with the same features (stage-pooled), as a diagnostic.
- Also report the same results excluding 7B math.
