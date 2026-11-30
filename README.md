# TrueCost

**Forecast an LLM agent run's token usage, with a calibrated budget, before the first model request.**

TrueCost is a DS 440 capstone project (Applied Data Science, The Pennsylvania State University, Group 1: Prabhat
Mattaparthi, Kartikeya Hitesh Rana, Rohan Samuel Sampath, Pururaj Singh and Bala Pavan Kumar Sri Abhilash Katigiri).
Agent workflows re-send their growing context on every model request, so a short task can use far more tokens than its
prompt. Using only information available before a run starts, TrueCost predicts the run's total tokens and gives an
upper budget whose coverage was checked on held-out tasks. During the run it updates the forecast after every
request, and it can stop the run once the updated estimate passes the budget.

**How every feature works:** [`FEATURES.md`](FEATURES.md) explains the forecast, the budget, the loop warning, stop at
budget, quotas, scheduling, routing, the training loop and the local correction, with their measured results.

This repository holds the working prototype, the trained models, the campaign data behind them, every analysis script
used in the paper, and the paper itself ([`paper/TrueCost_Paper.pdf`](paper/TrueCost_Paper.pdf)).

## Results in one table

Measured on 450 held-out task groups (1,800 runs) of a 12,000-attempt campaign on Penn State's ROAR cluster, with
qwen2.5-coder 7B and 14B and a six-request agent controller.

| | Value |
|---|---|
| Point forecast, mean absolute error | 342.5 tokens (per-family median baseline: 634) |
| Runs within the 90% budget | 97.1% |
| Task groups with every run within budget | 94.2% |
| Runs that hit the request cap, within budget | 80.4% |
| Pre-run "will this run loop?" classifier, AUC | 0.978 |
| Task-family classifier for typed tasks | 92.2% accuracy |

The results hold for qwen2.5-coder 7B/14B (Q4_K_M), this controller and eight task families. The app labels any
request outside that scope. Tokens measure usage, not money. See the paper for methods, limitations and the full
evidence.

## Run it

TrueCost is a local web app (Python and Flask). It runs on Windows, macOS and Linux with **Python 3.9 to 3.13**.
Forecasts, replays of recorded campaign runs and all dashboards work without any model. **Live** runs need
[Ollama](https://ollama.com/download) with the campaign models:

```bash
ollama pull qwen2.5-coder:7b
ollama pull qwen2.5-coder:14b
```

The 7B model is 4.7 GB. The 14B model is 9 GB and needs about 16 GB of RAM.

### From source (this repository)

```bash
git clone <this repository's URL> truecost
cd truecost/prototype
```

| | macOS / Linux | Windows |
|---|---|---|
| One-time setup | `./setup.sh` | double-click `setup_windows.bat` |
| Start | `./run.sh` | double-click `run_windows.bat` |

Setup creates a private environment in `prototype/.venv`, installs the pinned libraries, runs the 42 unit tests and an
end-to-end check (`smoke_test.py`). Start opens the app at http://127.0.0.1:8766. The same steps by hand:

```bash
python3 -m venv .venv                                   # Windows: py -3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt     # Windows: .venv\Scripts\python -m pip ...
.venv/bin/python -m pytest -q tests
.venv/bin/python smoke_test.py
.venv/bin/python -m truecost.app --artifacts artifacts --port 8766
```

Options: `OLLAMA_URL=http://HOST:11434` uses Ollama on another machine; `PORT=8800` changes the port.

### As an installable app

The release page has `TrueCost-0.1.0.zip`, a wheel plus double-click installers for each system (see
[`prototype/packaging/INSTALL.md`](prototype/packaging/INSTALL.md)). To build it yourself, run
`.venv/bin/python packaging/build_package.py` from `prototype/`.

### Try it

1. Pick a library task, choose **Replay**, and send. The forecast and budget appear before the run, the recorded run
   plays back, and the measured total is compared with the forecast.
2. Turn on **Stop at budget** and replay `dolly:8155` on 7B. The recorded run used 22,512 tokens; the guarded run
   stops after the first request at 1,142.
3. With Ollama running, choose **Live** and type your own task.

## Reproduce the results

Every reported number can be regenerated from the data in this repository. [`REPRODUCE.md`](REPRODUCE.md) maps each
paper section to its script, command and output file. The short version:

```bash
cd prototype
.venv/bin/python reproduce.py      # retrain from the campaign data and compare with the shipped model
.venv/bin/python smoke_test.py     # forecast, replay and stop-at-budget on a recorded task
```

On the machine that built the models (macOS, Apple silicon), `reproduce.py` gives byte-identical model files and the
same held-out metrics. On other systems the data hashes, the MAE and the cap-risk AUC still match, but the budget
factors (quantiles of out-of-fold training residuals) can shift slightly with floating-point differences between CPU
types: on Linux x86-64 the retrained check gave a mean budget of 3,122.5 tokens (shipped 3,031.6) and group coverage of
95.1% (shipped 94.2%). There the script requires coverage of at least 90% and a mean budget within 5% of the shipped
value. The app always uses the shipped model files in `prototype/artifacts/`, so its forecasts are the same everywhere. Continuous integration runs the tests and the end-to-end check on Windows, macOS and Linux
with Python 3.9 and 3.13, and runs `reproduce.py` on Linux.

## Repository layout

| Path | Contents |
|---|---|
| `prototype/` | The app: `truecost/` (controller, features, training, predictor, training loop, scheduler, Flask app and UI), `artifacts/` (trained models, task library, tokenizer), `tests/`, `packaging/` (wheel and installers), `roar/` (Slurm scripts used on the cluster) |
| `evidence/`, `evidence2/`, `evidence3/` | Campaign data: the audited export of 10,196 visible runs with its hashes, the frozen task file, the training-task inputs and the math regrade |
| `analysis_*/`, `audit_development_studies/` | One folder per analysis in the paper: frozen plan, script, results |
| `roar_calibration_p100/` | Raw results of the repaired-controller re-run (450 calibration tasks, both controllers) |
| `figures/` | Figure script and outputs |
| `FEATURES.md` | What each feature does, how it works and how well it was measured |
| `paper/` | The IEEE paper (LaTeX source and PDF) and the number audit (`paper/audit/`) |

## Data and privacy

The campaign uses public benchmark tasks (HumanEval, MBPP, GSM8K, Dolly, GovReport and TabFact). Their task text in
this repository remains under each dataset's own license. The confirmation partition's outcomes were never exported and
are not here.

The app saves every run you make, **including the task text you type**, in `prototype/artifacts/runs.sqlite`. Git
ignores that file and the app never sends it anywhere; keep it private. The app binds to 127.0.0.1 only. The code-test
runner limits run time (and, on macOS and Linux, file size) but is not a sandbox, so only run tests you trust.

## License

Code: MIT ([`LICENSE`](LICENSE)). Benchmark task text: the original datasets' licenses. `paper/IEEEtran.cls`: the
LaTeX Project Public License.
