#!/bin/bash
# TrueCost installer for macOS and Linux. Creates a private Python environment and installs the wheel in this folder.
# Usage: ./install.sh          (set PYTHON=/path/to/python3.x to choose the interpreter)
set -euo pipefail
cd "$(dirname "$0")"
VENV="${TRUECOST_VENV:-$HOME/.truecost-venv}"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.13 python3.12 python3.11 python3.10 python3.9 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3, 9) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null; then
      PY="$c"; break
    fi
  done
fi
if [ -z "$PY" ]; then
  echo "TrueCost needs Python 3.9 to 3.13. Install one from https://www.python.org/downloads/ and run this again."
  echo "(Or point to one: PYTHON=/path/to/python3.12 ./install.sh)"
  exit 1
fi
echo "==> Using $("$PY" -c 'import sys; print(sys.executable, sys.version.split()[0])')"
WHL=$(ls truecost-*.whl | tail -1)
echo "==> Creating environment in $VENV"
"$PY" -m venv "$VENV"
"$VENV/bin/python" -m pip install -q --upgrade pip
echo "==> Installing $WHL and its libraries (a few minutes the first time)"
"$VENV/bin/python" -m pip install -q "$WHL"
"$VENV/bin/python" -m pip install -q --force-reinstall --no-deps "$WHL"  # picks up a rebuilt wheel of the same version
"$VENV/bin/truecost" --where >/dev/null
echo
echo "Installed. Start TrueCost with:  ./start.sh   (on a Mac you can also double-click start_mac.command)"
echo "It opens http://127.0.0.1:8766 in your browser. Live runs need Ollama; see INSTALL.md."
