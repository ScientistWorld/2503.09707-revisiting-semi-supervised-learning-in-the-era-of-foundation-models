#!/bin/bash
# Hidden-test evaluation. Runs with no arguments: scores every method found in
# run directories under checkpoints/ (any directory holding a metadata.json
# with a known "experiment") against the official DTD split-1 test images.
# Any stale scoring/scores_test.json is deleted first; the file is written only
# by eval/test/. Optional arguments restrict scoring to explicit run dirs.

set -euo pipefail

cd "$(dirname "$0")/.."

rm -f scoring/scores_test.json
mkdir -p scoring

python eval/test/evaluate_predictions.py "$@" --output scoring/scores_test.json
