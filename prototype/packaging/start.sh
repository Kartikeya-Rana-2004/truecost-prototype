#!/bin/bash
# Start TrueCost (macOS / Linux). Extra options are passed through, e.g. ./start.sh --port 8800 --no-browser
VENV="${TRUECOST_VENV:-$HOME/.truecost-venv}"
if [ ! -x "$VENV/bin/truecost" ]; then
  echo "TrueCost is not installed yet. Run ./install.sh first."; exit 1
fi
exec "$VENV/bin/truecost" "$@"
