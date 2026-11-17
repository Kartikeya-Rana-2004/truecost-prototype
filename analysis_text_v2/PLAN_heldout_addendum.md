# v2 addendum — held-out evaluation of F2 (frozen before running)
Written 2026-11-08, after the CV results and before any calibration-partition evaluation with F2.
- Task text comes from evidence3/.../frozen/tasks.json (3,000 tasks; manifest ee380785… verified). First check that the training-task text equals training_task_inputs.json.
- Features: the F2 definitions from run_v2.py, unchanged. Models: M1 (log target), with v1 hyperparameters.
- Budget U1-F2: M1-F2 × exp(q̂), with q̂ from the training OOF group-max log residuals of F2 (2,100 groups, 90%), exactly as in v1.
- Fit on all training data and evaluate once on the calibration partition (1,800 runs / 450 groups), with the same metrics, tail definition and 2,000-resample group bootstrap as v1.
- Report alongside v1-F1. No further changes after viewing.
