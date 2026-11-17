# Calibrating the fixed controller on ROAR

Goal: collect runs of the prototype's **fixed** controller (the one without the V1 `expression_string` bug) on the
campaign's training and calibration tasks, then train and calibrate a forecast for it. The data comes from this
prototype's own controller code (`truecost/controller.py`), so it matches what the app runs. Each record carries the
controller's prompt hash (`controller_sha`).

Seed 440 only, both models. Campaign timing suggests about 2.5 GPU-hours for calibration (900 runs) and about
11.5 GPU-hours for training (4,200 runs); the fixed controller loops less, so it should be faster.

Work through the steps in order and stop at each checkpoint.

## Step 1 — ROAR, read-only check
Log in to ROAR, then:
```bash
hostname; whoami
cd ~/truecost_roar && ls
ls -l /storage/work/$USER/truecost_runtime/ollama/v0.35.1/bin/ollama
ls /storage/work/$USER/truecost_runtime/models/manifests/registry.ollama.ai/library/ 2>/dev/null
find ~/truecost_roar /storage/work/$USER -name tokenizer.json -size +1M 2>/dev/null | head
squeue -u "$USER"
```
**Checkpoint 1:** paste the output. Needed: the Ollama binary exists, `qwen2.5-coder` is in the model store, and
where `tokenizer.json` lives.

## Step 2 — Mac, copy the prototype up
```bash
rsync -a --exclude .venv --exclude artifacts/runs.sqlite --exclude 'artifacts_backup_*' --exclude artifacts/versions \
  --exclude artifacts/loop_ledger.jsonl --exclude artifacts/local_correction.json \
  "<path to your clone>/prototype/" <your_id>@submit.hpc.psu.edu:~/truecost_roar/TrueCost_Prototype/
```
The excludes keep your local chat runs (task text) off ROAR.

## Step 3 — ROAR, set up and test
```bash
cd ~/truecost_roar/TrueCost_Prototype
./roar/setup_roar.sh
.venv/bin/python -m pytest -q tests/test_collect.py tests/test_core.py -k "not predictor"
```
**Checkpoint 3:** the tests must pass. (`setup_roar.sh` runs the whole suite; tests that load the Mac-built model
files can fail if ROAR's scikit-learn differs. That does not affect collection.)

## Step 4 — ROAR, pilot (24 tasks × 2 models = 48 runs, about 15 minutes)
```bash
cd ~/truecost_roar/TrueCost_Prototype
MANIFEST=roar/manifest_pilot.jsonl SHARDS=1 sbatch --array=0-1 roar/collect_fixed.sbatch
squeue -u "$USER"
```
When both array elements are gone from `squeue`:
```bash
.venv/bin/python -m truecost.collect summary --manifest roar/manifest_pilot.jsonl runs/manifest_pilot_fixed_*.jsonl
tail -n 5 logs/truecost-fixed-*.log
```
**Checkpoint 4:** paste the summary. Expect 48 of 48 complete, no failures, and far fewer `request_limit` runs than
V1 had on math.

## Step 5 — ROAR, calibration tasks (450 × 2 = 900 runs)
```bash
MANIFEST=roar/manifest_calibration.jsonl SHARDS=2 sbatch --array=0-3 roar/collect_fixed.sbatch
```
Then the summary with `--manifest roar/manifest_calibration.jsonl runs/manifest_calibration_fixed_*.jsonl`.
If anything is missing, submit the same command again: finished attempts are skipped.
**Checkpoint 5:** paste the summary.

## Step 6 — ROAR, training tasks (2,100 × 2 = 4,200 runs)
```bash
MANIFEST=roar/manifest_training.jsonl SHARDS=4 sbatch --array=0-7 roar/collect_fixed.sbatch
```
Summary with `--manifest roar/manifest_training.jsonl runs/manifest_training_fixed_*.jsonl`.
**Checkpoint 6:** paste the summary.

## Step 7 — copy results to the Mac
On ROAR:
```bash
cd ~/truecost_roar/TrueCost_Prototype && tar -czf ~/truecost_fixed_runs.tar.gz runs/*.jsonl logs/
```
On the Mac:
```bash
scp <your_id>@submit.hpc.psu.edu:~/truecost_fixed_runs.tar.gz "<path to your clone>/"
```
Then the fixed-controller model is trained on the training runs and calibrated on the calibration runs, with the same
coverage gate as V1. The app drops the "uncalibrated" label only if it passes.

## Tokenizer (any time after Step 1)
Copy the `tokenizer.json` found in Step 1 to the Mac as `prototype/artifacts/tokenizer.json`. It is checked against
the campaign's recorded token counts before it is trusted.
