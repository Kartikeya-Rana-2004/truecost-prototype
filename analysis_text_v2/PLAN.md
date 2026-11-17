# TrueCost text-feature analysis v2 — frozen plan
Written 2026-11-08 before fitting. Extends analysis_tail_v1.

Data: the same visible export (sha256 1af58909…), training partition only (8,396 runs, 2,100 groups).
Task text: `evidence2/TrueCost_12000_Continuation_220/ml_feature_provenance/training_task_inputs.json` (2,100 training tasks; manifest ee380785…).
Calibration-partition task text is not available, so v2 is a CV-only comparison. No held-out claim is made.

## Feature sets
- F1 (v1 baseline): family, source_id, size_band, model, initial_input_tokens.
- F2 = F1 + text descriptors computed from instruction/context/public tests: instruction_chars, context_chars, instruction_words, context_words, context_lines, tests_chars, has_public_tests, digit_fraction, number_count, question_count, table_separators ('|' count), code_markers (count of "def ", "return", "```", "import "), log1p(total_chars).

## Models (hyperparameters identical to v1, no tuning)
M1 (HGB, log target) and M2 (HGB, quantile 0.9), each on F1 and F2. B0 median baseline for reference.

## Evaluation
- Five-fold GroupKFold by group_id, with the same fold construction as v1.
- Tail = actual ≥ P90 of training actuals (5,241), n=842.
- Cross-conformal budget: for each held-out fold k, the factor is the 90% conformal quantile of group-max log residuals from the OOF predictions of the other four folds, applied to fold k.
- Report run and group coverage, mean budget, tail and request-cap coverage, overall and by family.
- Report MAE/RMSE/bias, tail MAE/bias and the per-family MAE.
- Exploratory secondary analysis: the same metrics with 7B math rows excluded, because every 7B math run hit the request cap due to the calculator-schema bug (see roar regrade).

## Decision rule (set in advance)
F2 is preferred only if it lowers CV MAE AND does not reduce cross-conformal group coverage by more than 0.01.
