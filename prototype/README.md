# TrueCost prototype

A local web app that, before an agent run starts, forecasts its total token usage and a calibrated upper budget.
While the run goes, it updates the forecast after every model request and can stop the run once the updated estimate
passes the budget. Setup and the reproduction steps are in the repository's top-level `README.md` and `REPRODUCE.md`.

## Quick start

| | macOS / Linux | Windows |
|---|---|---|
| One-time setup (environment, tests, end-to-end check) | `./setup.sh` | `setup_windows.bat` |
| Start (opens http://127.0.0.1:8766) | `./run.sh` | `run_windows.bat` |
| Retrain from the campaign data and compare | `.venv/bin/python reproduce.py` | `.venv\Scripts\python reproduce.py` |

Live runs need [Ollama](https://ollama.com/download) with `qwen2.5-coder:7b` and/or `qwen2.5-coder:14b`. Replay mode,
forecasts and every dashboard work without it. `OLLAMA_URL` and `PORT` change the defaults.

## What the app does

* **Forecast before the run.** A gradient-boosted model on pre-execution features (model, family, source, input size,
  initial prompt length and 13 task-text descriptors) predicts the total tokens. The upper budget multiplies it by a
  split-conformal factor, the larger of the global and the family factor. Held out on 450 task groups: MAE 342.5
  tokens, 97.1% of runs and 94.2% of groups within budget, 80.4% of request-cap runs within budget.
* **Loop risk.** A classifier on the same features predicts whether the run will hit the six-request cap (held-out AUC
  0.978).
* **Updates during the run.** After each request a staged model forecasts the remaining tokens and the app shows the
  projected upper total.
* **Stop at budget** (off by default; the *Stop at budget* switch, or header `X-TrueCost-Stop-At-Budget: 1` on
  `/api/run`). When the projected upper total passes the budget, no further model request is sent and the run ends as
  `stopped_at_budget`.
* **Typed tasks.** Leave the family on *Auto* and a text classifier picks it (92.2% on held-out tasks); below 70%
  confidence the reply says it is unsure. Context, tests and a reference answer are optional.
* **Scope labels.** Requests outside the validated scope (other models, the repaired controller, prompts or sources
  outside a family's training range, automatically detected families) are labelled as not validated.
* **Training loop** (*Training loop* tab, `truecost/loop.py`). Every run is stored in `artifacts/runs.sqlite`. Live V1
  runs on a campaign model, outside the 450 calibration tasks, with a given or confidently detected family and not
  stopped early, are eligible as training data. *Retrain now* fits a candidate on campaign plus eligible runs. It is
  promoted only if held-out MAE does not rise, run and group coverage stay at or above 90% and cap-risk AUC does not
  fall; with 20 or more local runs it must also beat the active model on a held-out fifth of the local task groups.
  Versions live in `artifacts/versions/`; `artifacts/current.json` names the active one.
* **Local correction** (same tab). A per-family factor, shrunk toward the global mean, rescales the point forecast. It
  needs 5 runs on 3 tasks, is switched on only if it beats the uncorrected forecast in leave-one-task-out error, and
  never lowers the budget.
* **Operations views.** GPU scheduling simulation, 7B/14B routing, a capacity planner and team quotas. A run with a
  team key (header `X-TrueCost-Key`, keys in `artifacts/teams.json`) is refused before it starts if the team's
  month-to-date tokens plus the run's budget would pass its quota.
* **Two controllers.** `v1` is the campaign controller. `fixed` states the exact JSON keys and lets the calculator
  accept `expression_string`; its budgets are labelled not validated.

## Files

| Path | Contents |
|---|---|
| `truecost/controller.py`, `tools.py`, `tasks.py` | Six-request agent controller (V1 and fixed), tools, task checks |
| `truecost/transport.py`, `tokencount.py` | Ollama and replay transports, token counting |
| `truecost/features.py`, `train.py`, `predictor.py` | Features, the frozen training recipe, forecasts and budgets |
| `truecost/loop.py`, `metering.py`, `schedule.py` | Training loop and local correction, team quotas, scheduling simulator |
| `truecost/app.py`, `static/index.html`, `cli.py` | Flask app and UI; `cli.py` is the entry point of the installable package |
| `truecost/collect.py`, `roar/` | Batch collector and the Slurm scripts used on ROAR |
| `artifacts/` | Trained models and model card, task library, tokenizer, calibration, results used by the dashboards |
| `tests/` | Unit tests (`pytest`) and `replay_parity.py`, which replays raw ROAR ledgers (not included here) |
| `smoke_test.py`, `reproduce.py` | End-to-end check and retrain-and-compare |
| `packaging/` | Builds the installable wheel and the zip with installers for each system |

`artifacts/runs.sqlite` stores every run made in the app, **including the task text you type**. Git ignores it. Keep
it private.
