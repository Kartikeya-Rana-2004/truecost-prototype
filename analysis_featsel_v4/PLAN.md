# v4 feature-group selection — frozen plan (2026-11-08, before fitting)
Question (from the course feedback in the proposal): which pre-execution feature groups carry predictive signal, and does a compact subset retain performance?
Data: training partition, five-fold GroupKFold (the same folds as v1/v2), M1 (HGB, log target, v1 hyperparameters). The held-out partition is NOT used for selection.
Groups:
- MODEL: model
- TASK: family, source_id
- SIZE: size_band_ord, initial_input_tokens
- LEN: instruction_chars, context_chars, instruction_words, context_words, context_lines, tests_chars, has_public_tests, log_total_chars
- STRUCT: digit_fraction, number_count, question_count, table_separators, code_markers
Experiments: (a) full F2; (b) leave-one-group-out (5); (c) forward selection by group (greedy, adding the group that most lowers CV MAE, stopping when the gain is < 1%).
Metrics: CV MAE, tail MAE (actual ≥ 5,241), cross-conformal group coverage and mean budget (as in v2).
Reporting: every experiment is reported. No held-out evaluation of any subset chosen here (it would be selection on held-out data).
