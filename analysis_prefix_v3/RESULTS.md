# v3 staged remaining-token forecasting — results (CV only, training)
Plan sha 0cc8cbf2…. Ledgers reconcile 100% with the export (10,196 runs: request counts, totals, contiguous indices).
P0 = static F2 total forecast minus tokens so far. P1 = staged HGB on log1p(remaining) with prefix features. Budget = per-stage cross-conformal at 90%.

| After request k | Runs still going | Groups | Mean remaining | P0 MAE | P1 MAE | P1 bias | Budget run cov | Group cov | Mean budget | Cap AUC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6,742 | 1,693 | 1,986 | 479 | 346 | −103 | 0.947 | 0.900 | 3,097 | 0.977 |
| 2 | 2,376 | 773 | 2,234 | 1,043 | 411 | −183 | 0.931 | 0.899 | 3,470 | 0.966 |
| 3 | 928 | 452 | 3,580 | 1,765 | 463 | −349 | 0.905 | 0.903 | 5,262 | 0.925 |
| 4 | 916 | 449 | 2,596 | 1,517 | 253 | −207 | 0.895 | 0.893 | 3,112 | 0.883 |
| 5 | 912 | 448 | 1,401 | 1,119 | 104 | −76 | 0.904 | 0.902 | 1,575 | — |

From k=3 on, the surviving runs are almost exclusively runs that will hit the cap (912). About 700 of those are 7B math caused by the schema bug.
Excluding 7B math: k=1 P1 MAE 362 vs P0 418, coverage 0.941. At k≥3, about 110 groups of naturally looping runs remain, P1 underestimates 74–86% of them, coverage is about 0.57–0.61, and cap AUC falls to 0.68 (k=3).
Interpretation: one observed request already improves both the forecast and cap detection. Loops the controller does not cause (non-schema) remain hard to bound.
