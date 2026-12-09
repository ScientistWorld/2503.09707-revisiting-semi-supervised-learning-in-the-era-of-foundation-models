#!/bin/bash
# Uniform-random baseline (a floor; the paper's own baselines -- labeled-only
# PEFT, single-source self-training and single-VFM PET -- are produced together
# with the method by scripts/method.sh).
#
# Usage: bash scripts/baseline.sh [<shots>]
# Writes baseline/outputs/random_dtd_n<shots>/ (outside checkpoints/, so it is
# not part of the stored scores) and scores it on the visible slice.

set -euo pipefail

cd "$(dirname "$0")/.."

shots="${1:-3}"
run_dir="baseline/outputs/random_dtd_n${shots}"
python baseline/random_baseline.py \
  --splits "data/dtd_n${shots}_seed0.json" \
  --output-dir "$run_dir" \
  --experiment "dtd_n${shots}_clip_ssl"
python eval/train/evaluate_predictions.py "$run_dir" --output "$run_dir/scores_train.json"
