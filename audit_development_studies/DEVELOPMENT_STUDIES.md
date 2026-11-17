# Development studies — audited summary (2026-11-08)
Source: the evidence bundle. Script: audit_dev.py. Raw output: development_studies.json, schema_math_runs.csv.
All of these are development studies. None is an independent final test.

## A. Prospective 40-group assessment (`prospective-independent-development-assessment-v1`)
- 160 runs = 40 groups × 2 models × 2 seeds. All 160 have complete telemetry. 144 completed, 16 hit the step limit.
- The frozen V1 point prediction and upper budget were saved before each execution. Every prediction timestamp is earlier than its completion timestamp, which shows record order only.
- V1 point: MAE 687.4, median AE 58.4, bias −482.1, RMSE 4,703. MAE by model: 14B 139.4, 7B 1,235.4.
- One 7B loop on `govreport:787` (50,172 tokens; predicted 8,219) dominates. Excluding that group, MAE is 164.9.
- V1 upper budget: run coverage 97.5% (156/160), group coverage 95.0% (38/40). Mean budget 4,342 vs mean actual 3,663. Misses: govreport:787 7B ×2 (exceeded by 40,646 tokens) and dolly:9743 14B ×2 (exceeded by 8 tokens).
- Seeds are identical for 100% of task×model pairs.
- This matches the handoff's "V1 MAE ~687". The candidate's 694 sits in a separate predictions folder and was not recomputed here.

## B. Provisional 51-task cohort (`truecost-provisional51-development-v1`)
- 102 runs = 51 tasks × 2 models × seed 440. All complete. 95 completed, 7 hit the step limit.
- Predictions were saved before execution. The model file is a different candidate (30e0e343…).
- Point: MAE 141.9, median AE 55.8, bias −56.9, RMSE 264.6. MAE by model: 14B 114.0, 7B 169.9.
- Upper budget: run coverage 98.0% (100/102), group coverage 96.1%. Mean budget 3,562 vs mean actual 2,656. Both misses were small (dolly 7B, by 6 and 25 tokens).
- The README says relationship review is incomplete, so this is not an independent test.

## C. Targeted controller repeats on V1-failure tasks (7B, seed 440, sources from cohort B)
Tasks were chosen because V1 failed on them. This is not a random sample, so there is no general treatment-effect claim. At temperature 0, a V1 repeat would reproduce V1, so per-task differences reflect the controller change for these tasks only.
- Explicit-expression schema (9 tasks: gsm8k 80/73/205/37/2/189, tabfact, dolly:5004, mbpp:558): total tokens 35,969 → 7,697 (median per-task change −3,459). Request-limit terminations 7 → 1. Quality passes 0 → 2 (gsm8k:80, gsm8k:73). dolly has no binary metric. mbpp:558 still hit the request limit.
- Math-check variant (5 GSM8K tasks): 26,999 → 3,335 tokens. Request-limit terminations 5 → 0. Quality passes 0 → 2 (gsm8k:189, gsm8k:73).
- Most token savings come from removing the six-request loop, not from more correct answers.

## D. Natural-math prompt comparison (10 exposed GSM8K-style tasks, 7B, seed 440, paired)
- schema_only vs math_check: quality was identical on all 10 tasks (5/10 each). math_check added a median of +68 tokens (mean +31; range −341 to +102).
- No quality benefit from math_check on these tasks.

## E. 64-run paired V1 vs calculator-field-compat (job 56916785; see TrueCost_Controller_Full/paired_summary.json)
- 32/32 pairs complete, 8 groups. Mean group change −434 tokens, bootstrap 95% CI [−1,164, +439], which includes 0. Request-limit terminations 14 → 8. Quality 4/28 in both arms.
