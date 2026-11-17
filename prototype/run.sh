#!/bin/bash
# Start the TrueCost demo on http://127.0.0.1:8766 (uses local Ollama on port 11434 unless OLLAMA_URL is set).
set -euo pipefail
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || { echo "Run ./setup.sh first"; exit 1; }
OLLAMA_URL="${OLLAMA_URL:-http://127.0.0.1:11434}"
PORT="${PORT:-8766}"
if curl -s --max-time 3 "$OLLAMA_URL/api/tags" >/dev/null; then echo "Ollama reachable at $OLLAMA_URL"
else echo "WARNING: Ollama not reachable at $OLLAMA_URL - live runs will fail; replay mode still works."; fi
( sleep 2; open "http://127.0.0.1:$PORT" 2>/dev/null || xdg-open "http://127.0.0.1:$PORT" >/dev/null 2>&1 || true ) &
exec .venv/bin/python -m truecost.app --artifacts artifacts --ollama "$OLLAMA_URL" --port "$PORT"
