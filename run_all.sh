#!/usr/bin/env bash
# One command for the whole Mac run: venv, install, data, train, evaluate.
# Progress goes to train.log / eval.log; run.status holds the current stage.
set -euo pipefail
cd "$(dirname "$0")"

if [ "$(uname -sm)" != "Darwin arm64" ]; then
  echo "This script needs an Apple Silicon Mac (MLX)."; exit 1
fi
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || {
  echo "Need Python 3.10 or newer; found $("$PY" -V). Re-run with PYTHON=/path/to/python3.11 ./run_all.sh"; exit 1; }

caffeinate -i -w $$ &          # keep the Mac awake until this script exits
trap 'echo "FAILED at stage: $(cat run.status 2>/dev/null)" | tee run.status' ERR

echo "setup" > run.status
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
pip install -q -U pip
pip install -q -r requirements-mac.txt

echo "training" > run.status
SECONDS=0
./mac_train.sh 2>&1 | tee train.log
echo "train_seconds=$SECONDS" > run.meta

echo "evaluating" > run.status
python mac_evaluate.py 2>&1 | tee eval.log

echo "done" > run.status
echo "All done. Results are in results.json."
