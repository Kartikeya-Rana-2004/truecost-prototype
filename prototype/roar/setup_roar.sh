#!/bin/bash
# Run once on a ROAR login node, inside ~/truecost_roar/TrueCost_Prototype (copied from your Mac).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/truecost_roar/truecost_analysis_venv/bin/python"   # Python 3.12 venv used for the analysis; system python is 3.6
"$PY" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/python -m pytest -q tests -k "not predictor"
echo "If artifacts/models.joblib was built on the Mac with a different scikit-learn, retrain here:"
echo "  .venv/bin/python -m truecost.train --runs <csv> --tasks <tasks.json> --requests <requests.csv> --out artifacts"
