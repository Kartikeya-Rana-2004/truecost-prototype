# 7B/14B routing v1 (written 2026-11-12, before running)

Question: if each task goes to the 7B model unless the 14B model is predicted to be needed, how much GPU time and how
many tokens are saved, at a pass rate matched to always using 14B?

- Scope: families with a binary pass check only: coding (supplied tests), tabular (canonical label), math (lenient
  GSM8K regrade, `evidence2/truecost_math_regrade.csv`, last-number rule; the original numeric_exact check rejected
  full-sentence answers). Other families have only overlap scores and are reported descriptively, without a claim.
- Unit: task (seed 440; seeds identical). Each task has both models' pass, GPU wall-seconds (ROAR V100) and tokens.
- Router: two gradient-boosted classifiers (prototype HP) on pre-run features (family, source, size band, initial
  tokens, 13 text descriptors) predict P(pass | 7B) and P(pass | 14B). Send to 7B if P7 >= P14 - delta.
- delta: chosen by grouped 5-fold CV on training tasks as the largest value on a grid 0..0.5 (step 0.01) whose CV
  pass rate is at least the always-14B CV pass rate minus 1 point. Fixed before looking at calibration tasks.
- Held-out: calibration-partition tasks, evaluated once. Report pass rate, GPU-seconds and tokens for always-7B,
  always-14B, router, and oracle (7B if it passes, else 14B), overall and by family; group bootstrap CI (2,000) for
  router minus always-14B in pass rate and GPU-seconds.
- Caveat: math 7B passes are depressed by the campaign's tool-schema bug, so the router mostly learns to avoid 7B math.

## Addendum (2026-11-12, after the first run, before this rerun)
First run (kept in `results_route_v1_firstrun.json`): on these families 7B used more GPU time than 14B (it loops),
so the "smallest model" router cost +18% GPU-seconds for -2.4 points of pass rate. The delta grid was also one-sided
(only allowed more 7B). Changes, fixed before rerunning:
1. delta grid -0.50..0.50 (step 0.01); same selection rule (largest delta with CV pass >= always-14B CV pass - 1 pt).
2. A second router, `cost_router`: forecast each model's GPU time from the TrueCost point forecast (point model with
   POINT_HP, grouped out-of-fold on training, fit on all training for calibration) and the per-model linear
   seconds-per-token fit on training; send to 7B only if it is forecast cheaper AND P7 >= P14 - delta (delta chosen
   the same way, separately).
Both routers and the first run are reported.
