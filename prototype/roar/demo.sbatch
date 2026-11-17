#!/bin/bash
# ROAR fallback: one V100, campaign Ollama binary and model store, TrueCost app on the node's loopback.
#SBATCH --job-name=truecost-demo
#SBATCH --account=open
#SBATCH --partition=standard
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log
set -euo pipefail
cd "$HOME/truecost_roar/TrueCost_Prototype"
export OLLAMA_MODELS="/storage/work/$USER/truecost_runtime/models"
export OLLAMA_HOST="127.0.0.1:11445"
OLLAMA_BIN="/storage/work/$USER/truecost_runtime/ollama/v0.35.1/bin/ollama"
"$OLLAMA_BIN" serve > "ollama-$SLURM_JOB_ID.log" 2>&1 &
for i in $(seq 1 60); do curl -s "http://$OLLAMA_HOST/api/tags" >/dev/null && break; sleep 2; done
echo "NODE=$(hostname)  -> on your Mac: ssh -N -L 8766:127.0.0.1:8766 -J <your_id>@submit.hpc.psu.edu <your_id>@$(hostname)"
exec .venv/bin/python -m truecost.app --artifacts artifacts --ollama "http://$OLLAMA_HOST" --port 8766
