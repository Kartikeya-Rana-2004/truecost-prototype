# TrueCost features and how they work

This page describes every feature of the TrueCost prototype: what it does, how it works inside, where the code is,
and how well it was measured. The numbers come from the paper ([`paper/TrueCost_Paper.pdf`](paper/TrueCost_Paper.pdf))
and the result files in this repository. They hold for qwen2.5-coder 7B/14B (Q4_K_M), the six-request V1 controller
and the eight task families of the campaign. Tokens measure usage, not money or energy.

All code paths below are under `prototype/`.

| Feature | What it gives you | Code |
|---|---|---|
| [1. Pre-run forecast](#1-pre-run-forecast) | Expected total tokens before the first model request | `truecost/predictor.py`, `features.py`, `train.py` |
| [2. Calibrated budget](#2-calibrated-budget) | An upper bound that 97% of held-out runs stayed under | `predictor.py`, `train.py` |
| [3. Loop risk warning](#3-loop-risk-warning) | Probability, before the run, that it will hit the request cap | `predictor.py`, `train.py` |
| [4. Scope check](#4-scope-check) | A label on any request the measurements do not cover | `predictor.py` |
| [5. Task-family detection](#5-task-family-detection) | The task type of a typed task, with its confidence | `train.py`, `predictor.py` |
| [6. Token counting](#6-token-counting) | The prompt length the model will see, before running it | `tokencount.py` |
| [7. Live re-forecast](#7-live-re-forecast) | An updated total after every model request | `predictor.py`, `app.py` |
| [8. Stop at budget](#8-stop-at-budget) | Ends a runaway run once its projection passes the budget | `app.py`, `controller.py` |
| [9. Team keys, quotas and metering](#9-team-keys-quotas-and-metering) | Refuses a run that could push a team past its quota | `metering.py` |
| [10. Forecast-aware scheduling](#10-forecast-aware-scheduling) | Higher usable load on a fixed GPU pool (simulated) | `schedule.py` |
| [11. Model routing and planner](#11-model-routing-and-planner) | 7B/14B routing study and per-model throughput | `../analysis_route_v1/`, `app.py` |
| [12. Training loop](#12-training-loop) | Captures runs, retrains, promotes only through a strict gate | `loop.py` |
| [13. Local correction](#13-local-correction) | A light per-family adjustment learned from your own runs | `loop.py`, `predictor.py` |
| [14. Live runs and replay](#14-live-runs-and-replay) | Run the agent on Ollama, or replay recorded ROAR runs | `controller.py`, `transport.py` |

---

## The problem in one paragraph

An agent controller sends several model requests for one task, and each request re-sends the growing conversation. The
total tokens of a run are therefore much larger than its prompt, and they vary a lot: a short task can loop until the
request cap. TrueCost answers, before the run starts, "how many tokens will this use, and what is a safe upper bound?",
and then keeps that answer up to date while the run goes.

## The data behind every model

- A campaign on Penn State's ROAR cluster: 3,000 task groups, eight task families (classification, coding, extraction,
  grounded QA, ideation, math, summarization, tabular) from six public benchmarks, two models (qwen2.5-coder 7B and
  14B), two seeds, and a bounded six-request controller. Of 12,000 planned attempts, 11,996 produced complete token
  telemetry.
- The data is split by task group, so repeats of one task never fall on both sides: a **training** partition and a
  **calibration** partition of 450 held-out task groups (1,800 runs). Every number marked "held-out" below comes from
  those 450 groups. The calibration partition was never used for tuning.
- At temperature zero the two seeds gave identical token totals, so seeds are not independent replicates.

---

## 1. Pre-run forecast

**What it does.** Predicts the run's total tokens (input plus output over all requests) before the first request.

**How it works.**

1. The task becomes one feature row (`features.pre_row`), using only what is known before the run:
   - task family, benchmark source and model;
   - prompt size band (`<=512`, `513-2048`, `2049-4096`, `4097-8192` tokens) and the exact initial prompt tokens;
   - 13 text descriptors: characters, words and lines of the instruction, context and tests, and similar counts.
2. A gradient-boosted regressor (scikit-learn `HistGradientBoostingRegressor`: 400 iterations, learning rate 0.05,
   31 leaves, at least 20 samples per leaf, seed 440) predicts `log(1 + total_tokens)`.
3. The shipped model (M1-abs) is fitted with an absolute-error loss, so it predicts the conditional median.

**How well it works (held-out).**

| | Mean absolute error |
|---|---|
| TrueCost point forecast (M1-abs, prototype features) | **342.5 tokens** |
| Same model with squared-error loss (M1) | 370.5 tokens |
| Per-family median baseline | 634 tokens |

The median loss lowered error by 35 tokens (95% CI −55 to −16). Its cost: it underestimates the highest-usage decile
more (about 1,420 tokens on average, against 1,140).

## 2. Calibrated budget

**What it does.** Gives an upper budget next to the point forecast. Quotas and stop-at-budget both use the budget.

**How it works.** Split-conformal calibration with a multiplicative factor.

1. On the training partition, grouped 5-fold out-of-fold forecasts give one ratio per run: actual ÷ forecast.
2. The factor is the conformal quantile of those ratios at a 90% target (α = 0.10). One global factor is computed, and
   one per task family.
3. Budget = ⌈point forecast × factor⌉, where factor = max(global factor, family factor). The larger factor protects
   families whose runs vary more, such as coding and tabular.

**How well it works (held-out).**

| | Value |
|---|---|
| Runs within budget | **97.1%** |
| Task groups with every run within budget | **94.2%** |
| Runs that hit the request cap, within budget | 80.4% |

Capped runs are the hard case. Most of them came from a tool-schema mismatch in the campaign controller: the 7B model
sent `expression_string`, and the calculator read only `expression`. In two later prospective cohorts, budgets recorded
before execution covered 97.5% and 98.0% of runs.

## 3. Loop risk warning

**What it does.** Shows, before the run, the probability that it will use all six requests (the usual sign of a loop).

**How it works.** A gradient-boosted classifier on the same pre-run features, trained on whether each training run hit
the request cap. The app shows it as `cap_risk` next to the forecast.

**How well it works.** AUC **0.978** on the held-out partition.

## 4. Scope check

**What it does.** Labels every request that falls outside what the campaign measured, so a forecast is never presented
as validated when it is not.

**How it works.** `Predictor.scope()` compares the request with the ranges stored in `artifacts/calibration.json` and
adds a note for each of these cases:

- a model other than qwen2.5-coder 7B or 14B;
- a prompt over 8,192 tokens (rejected: the campaign never ran one);
- initial tokens outside the range seen for that family;
- a size band or benchmark source never seen for that family;
- an estimated rather than exact token count;
- a coding task without tests;
- a family that was auto-detected rather than given;
- a controller other than V1.

The response field `validated` is true only when there are no notes and the V1 controller is used. When it is false,
the forecast is still shown, with the reasons.

## 5. Task-family detection

**What it does.** When you type your own task, it guesses which of the eight families it belongs to.

**How it works.** TF-IDF features of the task text and a logistic-regression classifier, trained on the campaign tasks
(`train.fit_family_classifier`). A small structural adjustment uses signals such as whether tests are present or the
text has digits. `Predictor.guess_family()` returns the top family, its confidence and the alternatives.

**How well it works.** **92.2%** accuracy on held-out tasks. Guesses below 0.70 confidence are flagged in the UI, and
those runs are never used as training labels.

## 6. Token counting

**What it does.** Counts the prompt tokens exactly as the model will see them, before anything runs.

**How it works.** `tokencount.TokenCounter` renders the controller's messages in the model's ChatML template and
tokenizes them with the campaign tokenizer (`artifacts/tokenizer.json`). It reproduced the recorded initial and
prompt-plus-context counts for all 900 library task–model pairs. When a count must be estimated instead, the scope
check says so.

## 7. Live re-forecast

**What it does.** After each model request, updates the forecast of the run's total.

**How it works.** `Predictor.update()` runs after request *k* (for *k* ≤ 5):

1. It adds prefix features from the requests so far: tokens used, input and output of the last request, the largest
   output, context growth and the share of long outputs.
2. A staged regressor predicts the **remaining** tokens.
3. A stage-specific conformal factor (one per *k*, fitted like the budget factor) turns that into a remaining-token
   upper bound.
4. It returns `projected_total`, `projected_upper` (tokens used plus the remaining upper bound), an updated cap risk,
   and `alert = true` when `projected_upper` passes the original budget.

Forecasts that use the first observed requests sharply reduce remaining-token error. On 25 local runs, the error fell
from MAE 573 at the start of the run to 361 after the first request.

## 8. Stop at budget

**What it does.** Ends a run once its updated projection passes the budget, instead of letting it spend all six
requests.

**How it works.**

- It is opt-in, per run: the client sends the header `X-TrueCost-Stop-At-Budget: 1` (the **Stop at budget** switch in
  the UI). Request bodies do not change.
- After each request the app calls `update()`. If `projected_upper` is above the budget, the controller sends no
  further model request and the run ends with termination `stopped_at_budget`.
- The guard acts between requests, so the first reply is always spent.
- Stopped runs are never used for training, because their totals are truncated.

**Example (held-out replay).** Task `dolly:8155` on 7B: forecast 189, budget 439. The recorded run used **22,512**
tokens over six requests. After request 1 the projection was 38,386, so the guarded replay stopped there at **1,142**
tokens (118 input, 1,024 output).

## 9. Team keys, quotas and metering

**What it does.** Attributes every run to a team and app, and refuses a run before it starts if it could push the team
past its monthly token quota.

**How it works.**

- A caller sends `X-TrueCost-Key`. Keys map to a team, an app and a priority tag in `artifacts/teams.json`:

  ```json
  {"teams": {"research": {"monthly_token_quota": 200000}},
   "keys": {"tc-demo-research-notebook": {"team": "research", "app": "notebook", "priority": "batch"}}}
  ```

- With no header, the run is metered as team `unassigned` with no quota, so the plain demo works unchanged.
- An unknown key is refused (HTTP 401).
- **Admission uses the calibrated budget, not the point forecast.** A run is refused (HTTP 429) when the team's metered
  tokens this calendar month (UTC) plus the run's budget would pass the quota. The quota is enforced before any tokens
  are spent.
- `GET /api/usage` reports metered tokens by team, app and model, and each team's quota position.

The keys are local demo labels, not secrets.

## 10. Forecast-aware scheduling

**What it does.** Shows how forecasts let a fixed GPU pool take more load while urgent requests still start quickly.
This is a simulation on measured data, not a production scheduler.

**How it works.** `schedule.py` is a discrete-event simulation. It replays the measured ROAR wall-clock durations of
900 calibration attempts on four GPUs, one attempt per GPU, with no preemption and 20% of jobs tagged critical. Jobs
arrive as a Poisson process. The policies differ only in which waiting job a free GPU takes next:

| Policy | Rule |
|---|---|
| `fifo` | Arrival order (a plain gateway) |
| `priority` | Critical jobs first, then arrival order |
| `forecast` | Critical first, then the job with the smallest **forecast** GPU time |
| `forecast_aged` | As `forecast`, but a batch job that has waited too long goes next |
| `oracle` | As `forecast` with the true GPU time (an upper bound, not achievable) |

**Result.** The highest load that met both latency targets:

| Policy | Highest load |
|---|---|
| First-come-first-served | 0.62 |
| Priority tags | 0.84 |
| Priority + shortest-forecast-first | **0.92** |

The cost is a longer batch tail: p99 of 241 s against 87 s at load 0.90. The forecast's GPU-time ranking had a Spearman
correlation of 0.80 with the measured durations.

## 11. Model routing and planner

**What it does.** Tests whether sending a task to the smaller 7B model, when the 14B model is not needed, saves GPU
time. The planner view shows measured throughput per model.

**How it works.** `analysis_route_v1/` (plan written before running) trains two classifiers on pre-run features that
predict whether each model will pass. A second router also uses TrueCost's forecast of each model's GPU time. Both were
evaluated once on the 165 held-out tasks whose answers can be checked (coding, tabular and math).

**Result: no gain on this campaign, reported as such.** 7B passed less often (0.42 against 0.60) and used about twice
the GPU time of 14B, because it looped. The forecast-informed router therefore sent only 1.2% of tasks to 7B.
`GET /api/routing` returns these results. `GET /api/planner` returns mean seconds, mean tokens and tokens per second
per model from the 900 replayed attempts.

## 12. Training loop

**What it does.** Learns from the runs you make, without ever silently making the model worse.

**How it works.**

1. **Capture.** Every finished run is stored locally (`artifacts/runs.sqlite`, table `captured`) with its task text,
   the exact feature row and forecast used before it started, the per-request ledger, total tokens, termination and
   quality.
2. **Eligibility.** A run can be used for training only if all of these hold:
   - it is a live run (replays repeat campaign data);
   - it used the V1 controller and a campaign model;
   - its task is outside the 450 calibration tasks (they stay held out for the gate);
   - its family was given, or detected with at least 0.70 confidence;
   - it was not stopped at budget (its total would be truncated).
3. **Retrain.** All models are refitted on campaign plus eligible local runs. Repeats of one task share a group id (a
   hash of the task text), so they stay in one cross-validation fold.
4. **Promotion gate (fails closed).** The candidate is scored on the same held-out partition as the active model. It is
   promoted only if:
   - held-out MAE is not worse (no tolerance);
   - run coverage and group coverage are both at least 0.90;
   - cap-risk AUC does not fall;
   - once 20 local runs exist, it also beats the active model on a held-out fifth of the local task groups.

   Otherwise it is kept on disk as rejected and the active model does not change.
5. **Ledger and rollback.** Every attempt is logged. Rollback switches `artifacts/current.json` to any earlier promoted
   version without retraining.

The shipped M1-abs model was promoted through this gate.

## 13. Local correction

**What it does.** A few local runs cannot move a model trained on 12,000 runs. The local correction is a lighter
adjustment that adapts the forecast to your own kind of tasks.

**How it works.** The campaign model stays frozen. A per-family multiplicative factor *c_f* rescales its point forecast.

- Each eligible local run gives a residual *r = log(actual) − log(forecast)*.
- The global mean is shrunk toward zero: *r̄ = Σr / (n + 5)*.
- Each family's value is shrunk toward that global mean: *log c_f = (n_f · r̄_f + 5 · r̄) / (n_f + 5)*. Families with
  few runs stay close to the global value.
- Corrected point = forecast × *c_f*.
- **The budget is never lowered:** budget = max(campaign budget, ⌈corrected point × factor⌉), so the correction cannot
  reduce coverage.

**Gate (fails closed).** It needs at least 5 runs on at least 3 tasks. It is judged by leave-one-task-out error on the
local runs and is switched on only if it beats the uncorrected forecast. It applies only to the model version it was
fitted on; after a promotion or rollback it must be refitted.

**Result.** On 8 runs the first fit failed the check (MAE 947 against 855). Refitted with 25 runs on 15 tasks, it passed
(leave-one-task-out MAE 440 against 507, −13%). It ships switched off by default.

## 14. Live runs and replay

**What it does.** Runs the same agent the campaign used, on your machine, or replays a recorded campaign run.

**How it works.**

- `controller.py` is a faithful port of the campaign's six-request controller (16,384-token context, at most 1,024
  output tokens per request). It has two variants:
  - `v1`: the exact campaign controller, including its tool-schema bug. All models are calibrated for this one.
  - `fixed`: an explicit JSON schema in the prompt, and a calculator that also accepts `expression_string`. Its token
    usage is not calibrated. On a re-run of the 450 calibration tasks, 7B used 25% fewer tokens with it (786,544
    against 1,043,505), but it still looped on other families.
- **Live** mode sends requests to Ollama (`transport.OllamaTransport`). **Replay** mode feeds the recorded ROAR replies
  back in order, so forecasts, the stop guard and the dashboards work without any model installed.
- Coding tasks run their tests in a subprocess with a time limit and, on macOS and Linux, a file-size limit. This is not
  a sandbox, so only run tests you trust.

---

## HTTP API

The app binds to 127.0.0.1 only.

| Endpoint | Purpose |
|---|---|
| `GET /api/status` | Ollama status, installed models, whether their weights match the campaign, active model card |
| `GET /api/library`, `GET /api/task/<id>` | The task library and its recorded runs |
| `POST /api/family` | Task-family guess for typed text |
| `POST /api/predict` | Forecast, budget, cap risk and scope notes, without running |
| `POST /api/run` | Runs or replays a task. Streams (server-sent events) the forecast, one event per request with its update, and a final report |
| `GET /api/history`, `GET /api/usage` | Recent runs; metered usage and quota position |
| `GET /api/schedule` | The saved scheduling study |
| `POST /api/schedule` | A small live simulation for chosen `gpus`, `load` and `critical_share` |
| `GET /api/routing`, `GET /api/planner` | Routing study and per-model throughput |
| `GET /api/loop` | Training-loop state: captured runs, versions, last gate result, correction |
| `GET /api/loop/export` | Downloads your captured runs as JSONL (includes your task text) |
| `POST /api/loop/retrain` | Fits a candidate and runs the promotion gate |
| `POST /api/loop/activate` | Switches to an earlier promoted version (rollback) |
| `POST /api/loop/correct`, `POST /api/loop/correction` | Fits the local correction; switches it on or off |

Optional headers on `/api/predict` and `/api/run`: `X-TrueCost-Key` (team metering) and
`X-TrueCost-Stop-At-Budget: 1` (stop guard). Request bodies do not change.

## Privacy

Everything runs locally. The app saves every run you make, **including the task text you type**, in
`artifacts/runs.sqlite`. The local correction file and the loop ledger are saved next to it. Git ignores these files
and the app never sends them anywhere.

## Limits

- Results hold for qwen2.5-coder 7B/14B (Q4_K_M), the V1 controller and these eight task families. Other models,
  controllers and task types are labeled out of scope.
- Runs that loop for reasons other than the controller bug remain hard to forecast before they start. The live
  re-forecast and the stop guard are the practical bound.
- The scheduling and routing results come from simulations and studies on campaign data, not production measurements.
- Tokens are reported as usage, not money or energy.
