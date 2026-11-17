#!/bin/bash
# Double-click in Finder to start TrueCost. Close this window (or press Ctrl+C) to stop it.
cd "$(dirname "$0")"
if [ ! -x "${TRUECOST_VENV:-$HOME/.truecost-venv}/bin/truecost" ]; then
  echo "First run: installing TrueCost..."; ./install.sh || { read -r -p "Install failed. Press Return to close."; exit 1; }
fi
exec ./start.sh
