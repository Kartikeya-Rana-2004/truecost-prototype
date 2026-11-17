#!/bin/bash
# Collect fixed-controller runs on ROAR with this prototype's own controller (the one the app uses).
# One array element = one model and one shard. Array size = 2 x SHARDS (index i: model = MODELS[i % 2], shard = i / 2).
#   MANIFEST=roar/manifest_pilot.jsonl       SHARDS=1 sbatch --array=0-1 roar/collect_fixed.sbatch
#   MANIFEST=roar/manifest_calibration.jsonl SHARDS=2 sbatch --array=0-3 roar/collect_fixed.sbatch
# Resubmitting the same command resumes: finished attempts are skipped.
# Resource flags copied from roar/demo.sbatch, which already ran on ROAR. Adjust --time if the scheduler requires it.
#SBATCH --job-name=truecost-fixed
#SBATCH --account=open
#SBATCH --partition=standard
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.log
set -euo pipefail
cd "$HOME/truecost_roar/TrueCost_Prototype"
MANIFEST="${MANIFEST:?set MANIFEST, e.g. roar/manifest_pilot.jsonl}"
SHARDS="${SHARDS:-1}"; CONTROLLER="${CONTROLLER:-fixed}"; SEED="${SEED:-440}"; TIMEOUT="${TIMEOUT:-480}"
MODELS=(qwen2.5-coder:7b qwen2.5-coder:14b)
i="${SLURM_ARRAY_TASK_ID:?submit with --array}"; MODEL="${MODELS[$((i % 2))]}"; SHARD=$((i / 2))
mkdir -p runs logs

export OLLAMA_MODELS="/storage/work/$USER/truecost_runtime/models"
export OLLAMA_HOST="127.0.0.1:11445"
OLLAMA_BIN="/storage/work/$USER/truecost_runtime/ollama/v0.35.1/bin/ollama"
"$OLLAMA_BIN" serve > "logs/ollama-${SLURM_JOB_ID}.log" 2>&1 &
for _ in $(seq 1 60); do curl -s "http://$OLLAMA_HOST/api/tags" >/dev/null && break; sleep 2; done
curl -s "http://$OLLAMA_HOST/api/tags" | grep -q "\"$MODEL\"" || { echo "Model $MODEL is not in $OLLAMA_MODELS"; exit 1; }

OUT="runs/$(basename "$MANIFEST" .jsonl)_${CONTROLLER}_${MODEL//[:.]/-}_seed${SEED}_s${SHARD}of${SHARDS}.jsonl"
echo "node $(hostname) model $MODEL shard $SHARD/$SHARDS -> $OUT"
.venv/bin/python -m truecost.collect run --manifest "$MANIFEST" --model "$MODEL" --controller "$CONTROLLER" --seed "$SEED" \
  --ollama "http://$OLLAMA_HOST" --out "$OUT" --shard "$SHARD" --of "$SHARDS" --timeout "$TIMEOUT"
