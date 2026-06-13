#!/bin/bash
# Visible train-slice evaluation for future improvement agents.
# Mirrors scripts/evaluate.sh: pass one or more run directories containing
# metadata.json and *_predictions.json files. Writes scoring/scores_train.json.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p scoring

if [ "$#" -lt 1 ]; then
  echo "Usage: bash scripts/evaluate_train.sh <run_dir> [<run_dir> ...]" >&2
  exit 2
fi

python eval/train/evaluate_predictions.py "$@" --output scoring/scores_train.json
