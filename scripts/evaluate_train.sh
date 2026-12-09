#!/bin/bash
# Visible-slice evaluation (752 held-out validation images, 16 per class).
# Same submission contract and scoring rules as the hidden test: with no
# arguments it scores every method found in run directories under
# checkpoints/. Writes scoring/scores_train.json via eval/train/.

set -euo pipefail

cd "$(dirname "$0")/.."

rm -f scoring/scores_train.json
mkdir -p scoring

python eval/train/evaluate_predictions.py "$@" --output scoring/scores_train.json
