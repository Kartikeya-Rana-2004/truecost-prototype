# v4 feature-group selection — results (training, grouped CV; plan sha c85008a7…)
| Set | p | MAE | Tail MAE | Group cov | Mean budget |
|---|---:|---:|---:|---:|---:|
| Full F2 | 18 | 395.6 | 1,836 | 0.900 | 2,665 |
| −MODEL | 17 | 642.2 | 2,564 | 0.901 | 4,003 |
| −LEN | 10 | 439.2 | 2,003 | 0.904 | 2,749 |
| −TASK | 16 | 427.7 | 1,880 | 0.901 | 2,875 |
| −STRUCT | 13 | 404.9 | 1,858 | 0.900 | 2,721 |
| −SIZE | 16 | 402.4 | 1,862 | 0.900 | 2,697 |
| Forward: LEN | 8 | 679.6 | 2,607 | 0.900 | 4,383 |
| +MODEL | 9 | 490.3 | 2,008 | 0.900 | 3,075 |
| +TASK (compact) | 11 | 417.4 | 1,905 | 0.900 | 2,689 |
| +STRUCT | 16 | 402.4 | 1,862 | 0.900 | 2,697 |
| +SIZE | 18 | 395.7 | 1,836 | 0.900 | 2,666 |
Under the ≥1% rule, greedy forward selection kept all five blocks (STRUCT −3.6%, SIZE −1.7%). The 11-feature set is the compact intermediate point. Coverage is constant because conformal calibration adapts the budget width, so features buy tighter budgets. No held-out evaluation of the subsets was run.
