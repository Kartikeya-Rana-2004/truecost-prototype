#!/bin/bash
# One-time setup on macOS or Linux: creates .venv, installs the pinned libraries, runs the tests and an end-to-end check.
# The trained models ship in artifacts/. To retrain them from the campaign data and compare, run: .venv/bin/python reproduce.py
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.13 python3.12 python3.11 python3.10 python3.9 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3, 9) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null; then
      PY="$c"; break
    fi
  done
fi
[ -n "$PY" ] || { echo "Python 3.9 to 3.13 is needed (https://www.python.org/downloads/). Or: PYTHON=/path/to/python3.12 ./setup.sh"; exit 1; }
echo "==> Using $("$PY" -c 'import sys; print(sys.executable, sys.version.split()[0])')"
echo "==> Creating virtual environment (.venv)"
"$PY" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt
echo "==> Running tests"
.venv/bin/python -m pytest -q tests
echo "==> End-to-end check (forecast, replay, stop at budget; no Ollama needed)"
.venv/bin/python smoke_test.py
echo "==> Setup complete. Start the app with: ./run.sh"
