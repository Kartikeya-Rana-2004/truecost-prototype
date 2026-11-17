# v3 — loss choice for M1-F2 (written 2026-11-12, before running this script)

Question: does fitting M1 with absolute-error loss on log(1+T) (a conditional-median model) instead of squared error
lower point error, and what does it do to bias, the tail and the conformal budget?

Provenance and honesty notes
- The candidate came from grouped 5-fold CV on the training partition in the prototype
  (`ui_design_v4/forecast_chat/cv3.py`, `cv4.py`, 2026-11-11): CV MAE 397.0 -> 348.8; tuned settings gave no gain.
- The prototype's promotion gate then evaluated it once on the calibration partition (MAE 370.5 -> 342.5). That
  partition was therefore already seen for this candidate; as in v1/v2 it is a held-out development check, not an
  untouched test. No settings are changed after viewing.

Protocol (identical to v2 except the loss)
- Features F2 and data build exactly as `analysis_text_v2/run_v2_heldout.py`; HP unchanged (400 it, lr 0.05, 31 leaves,
  min leaf 20, seed 440). Models: M1 (squared, = v2) and M1-abs (`loss="absolute_error"`), both on log1p(total tokens).
- CV: same five GroupKFold folds as v2 (groups sorted, then indexed). Cross-conformal U1 per fold from the other four
  folds' group-max log residuals, 90%.
- Held-out: fit on all training; U1 factor from training OOF group-max log residuals; evaluate on the calibration
  partition (1,800 runs / 450 groups). Metrics, tail (top decile of actual) and 2,000-resample group bootstrap as v2.
