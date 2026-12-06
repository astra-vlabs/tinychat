#!/usr/bin/env sh
# Starts Shamwari on macOS/Linux at http://127.0.0.1:8000  (Windows: start.bat)
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "Shamwari is not set up yet. Run:  python3 setup.py"
  exit 1
fi
exec .venv/bin/python -m app.server
