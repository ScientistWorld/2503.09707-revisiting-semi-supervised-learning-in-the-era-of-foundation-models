#!/bin/bash
# Held-out test-slice evaluation for final methods.
# Mirrors scripts/evaluate.sh: pass the same run directories used for train
# scoring. Writes scoring/scores_test.json via eval/test/.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p scoring

if [ "$#" -lt 1 ]; then
  echo "Usage: bash scripts/evaluate_test.sh <run_dir> [<run_dir> ...]" >&2
  exit 2
fi

python eval/test/evaluate_predictions.py "$@" \
  --output scoring/scores_test.json \
  --train-scores scoring/scores_train.json
