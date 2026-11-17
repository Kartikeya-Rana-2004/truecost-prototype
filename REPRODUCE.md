# Reproducing the results

Every number in the paper comes from the data in this repository and a script in this repository. This page lists,
for each part of the paper, the command that regenerates it and the file it writes.

## Setup

Set up the prototype environment once (see the [README](README.md)): `prototype/setup.sh` on macOS/Linux or
`prototype\setup_windows.bat` on Windows. Every command below uses that environment's Python:

* macOS/Linux, from a folder one level below the repository root: `../prototype/.venv/bin/python`
* Windows: `..\prototype\.venv\Scripts\python`

The figures also need matplotlib: `prototype/.venv/bin/python -m pip install matplotlib`.

All scripts use fixed seeds (440). Most outputs are deterministic. Small floating-point differences across operating
systems, CPU types or library versions can move the last digit of a metric. The split-conformal budget factors are
quantiles of out-of-fold residuals, so they are the most sensitive: retraining on Linux x86-64 moved the held-out mean
budget from 3,031.6 to 3,122.5 tokens and group coverage from 94.2% to 95.1%, with the same MAE and AUC. The paper's
numbers were produced on macOS (Apple silicon), where `reproduce.py` gives byte-identical model files.

Several scripts **overwrite** the result files that are committed here. Run them on a clean checkout and use
`git diff` to see whether anything changed.

## The data

| File | What it is |
|---|---|
| `evidence/TrueCost_12000_Continuation_220/exports/20261020T021459Z/audited_visible_runs.csv` | The audited export: 10,196 complete runs (training and calibration partitions), one row per attempt. `export_hashes.json` holds its SHA-256; `audit_summary.json` and `assignment_dispositions.csv` account for all 12,000 planned attempts. In `assignment_dispositions.csv` the cluster home folder in the `evidence_path` column is replaced by `<cluster_home>`, so that one file no longer matches its recorded hash; the other two do. |
| `evidence3/TrueCost_LargeScale_12000_Reviewed_v2/frozen/tasks.json` | The 3,000 frozen task groups (instruction, context, tests, partition). `manifest.json` holds the manifest hash. |
| `evidence2/TrueCost_12000_Continuation_220/ml_feature_provenance/training_task_inputs.json` | Task inputs for the training partition (text features). |
| `evidence2/truecost_math_regrade.csv` | Read-only lenient regrade of the math answers against the GSM8K references. |
| `analysis_prefix_v3/requests.csv` | One row per model request, built from the raw ROAR ledgers and reconciled with the export. The raw ledgers are not in this repository, so `build_requests.py` cannot be re-run here. |
| `roar_calibration_p100/*.jsonl` | Repaired-controller re-run: 450 calibration tasks, both controllers, both models. |

Outcomes of the confirmation partition were never exported and are not here.

## Paper section to command

Run each command from the folder named in the first column.

| Paper | Folder | Command | Writes |
|---|---|---|---|
| Methods tables, usage distribution, cap rates | repository root | `prototype/.venv/bin/python paper/audit/check_data.py` | `paper/audit/check_data.json` |
| Point forecasts, budgets, tail (B0, M1, M2; Fig. 2) | `analysis_tail_v1/` | `../prototype/.venv/bin/python run_analysis.py cv`, then `... run_analysis.py eval` | `results_cv.json`, `results_eval.json`, prediction CSVs |
| Task-text features (F2) | `analysis_text_v2/` | `../prototype/.venv/bin/python run_v2.py`, then `run_v2_heldout.py` | `results_v2_cv.json`, `results_v2_heldout.json`, `predictions_v2_heldout.csv` |
| Loss choice (median loss, M1-abs) | `analysis_loss_v3/` | `../prototype/.venv/bin/python run_v3.py` | `results_v3.json`, `predictions_v3_heldout.csv` |
| Feature-group selection | `analysis_featsel_v4/` | `../prototype/.venv/bin/python run_v4.py` (needs `analysis_text_v2/oof_v2.csv`) | `results_v4.json` |
| Staged forecasts | `analysis_prefix_v3/` | `../prototype/.venv/bin/python run_v3.py` | `results_v3_cv.json`, `oof_v3.csv` |
| Shipped prototype model and its held-out check | `prototype/` | `.venv/bin/python reproduce.py` | nothing (trains in a temporary folder and compares; see the note on budget factors above) |
| Stop at budget (`dolly:8155`, 22,512 → 1,142) | `prototype/` | `.venv/bin/python smoke_test.py` | nothing |
| Risk-banded budget (negative result) | `prototype/` | `.venv/bin/python ../analysis_bandconf_v1/bandconf.py --final` | `analysis_bandconf_v1/bandconf_cv.json`; calibration lines are printed |
| Scheduling simulation | `analysis_sched_v1/` | `../prototype/.venv/bin/python run_sched.py` | `results_sched_v1.json`, and the app's `prototype/artifacts/schedule_*.json` |
| 7B/14B routing | `analysis_route_v1/` | `../prototype/.venv/bin/python run_route.py` | `results_route_v1.json`, and `prototype/artifacts/routing_results.json` |
| Repaired controller (Table VIII, 14B partial result, hardware drift) | `roar_calibration_p100/` | `python3 compare.py` (standard library only) | nothing (prints the tables) |
| Figures 1-3 | `figures/` | `../prototype/.venv/bin/python make_figures.py` | `fig*.pdf`, `fig*.png` |
| Number audit (every number in the paper vs saved results) | repository root | `python3 paper/audit/match_numbers.py` | `paper/audit/number_matches.json` |

`paper/audit/AUDIT.md` records the audit, including which numbers were checked by hand.

## What cannot be re-run from this repository

* **The campaign itself.** It used about 12,000 GPU attempts on Penn State's ROAR cluster. The collector
  (`prototype/truecost/collect.py`) and the Slurm scripts (`prototype/roar/`) are here, so it can be repeated on any
  Slurm cluster with GPUs and Ollama. See `prototype/roar/FIXED_CONTROLLER_GUIDE.md`. The scripts expect Ollama and the
  models under `/storage/work/$USER/truecost_runtime/`; change those paths for another cluster, and replace `<your_id>`
  with your cluster login.
* **Development studies** (`audit_development_studies/`). The results JSON is here, but the raw study folders are
  not.
* **The prototype's local runs** (local correction, local error breakdown in the paper). They were measured on runs
  typed into the app, which hold private text and are not published. The code (`prototype/truecost/loop.py`) is here
  and produces the same report from your own runs.

## Building the paper

```bash
cd paper
pdflatex TrueCost_Paper.tex
pdflatex TrueCost_Paper.tex
```

`IEEEtran.cls` is included. The figure PDFs in `paper/` are copies of `figures/*.pdf`.
