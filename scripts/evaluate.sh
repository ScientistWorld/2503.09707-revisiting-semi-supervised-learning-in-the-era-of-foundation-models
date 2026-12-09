#!/bin/bash
# Standard evaluation entry point. Self-contained (uses only eval/, never
# method/). Scores saved prediction artifacts on the visible slice (752
# held-out validation images) and writes scoring/scores.json, nested as
#   {"experiments": {<experiment>: {"results": {<method>: {<metric>: value}}}}}
# with experiment/metric names matching scoring/reference.json.
#
# Usage:
#   bash scripts/evaluate.sh                 # every run dir under checkpoints/
#   bash scripts/evaluate.sh <run_dir> ...   # only these run dirs
#
# Test answers are not available here; the hidden test (eval/test/) applies
# the same rules to the official DTD test split.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p scoring

python eval/train/evaluate_predictions.py "$@" --output scoring/scores.json
