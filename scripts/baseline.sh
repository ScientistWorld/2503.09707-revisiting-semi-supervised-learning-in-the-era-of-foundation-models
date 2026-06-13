#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -euo pipefail

cd "$(dirname "$0")/.."

shots="${1:-3}"
run_dir="checkpoints/random_dtd_n${shots}"
split_file="data/dtd_n${shots}_seed0.json"

python data/dtd_ssl.py --root data/downloads --shots "$shots" --seed 0 --output "$split_file"
python baseline/random_baseline.py \
  --splits "$split_file" \
  --output-dir "$run_dir" \
  --experiment "dtd_n${shots}_clip_pet"
python eval/evaluate_predictions.py "$run_dir" --output "$run_dir/scores.json"

echo "Random baseline artifact and local score written to $run_dir. It is not included in scoring/scores.json because the paper does not report a random baseline for Table 3."
