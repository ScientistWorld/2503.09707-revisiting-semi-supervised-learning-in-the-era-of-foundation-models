#!/bin/bash
# Run the paper's VFM-source pseudo-label ensemble ablation on DTD.

set -euo pipefail

cd "$(dirname "$0")/.."

shots="${1:-3}"
run_dir="checkpoints/vfm_ensemble_dtd_n${shots}"
split_file="data/dtd_n${shots}_seed0.json"

python data/dtd_ssl.py --root data/downloads --shots "$shots" --seed 0 --output "$split_file"
mkdir -p "$run_dir"
rm -f "$run_dir"/*_predictions.json "$run_dir"/metadata.json

python method/vpet_vfm_ensemble.py \
  --splits "$split_file" \
  --output-dir "$run_dir" \
  --experiment "dtd_n${shots}_vfm_ensemble" \
  --shots "$shots" \
  --teacher-epochs "${VPET_TEACHER_EPOCHS:-50}" \
  --student-epochs "${VPET_STUDENT_EPOCHS:-30}" \
  --batch-size "${VPET_BATCH_SIZE:-32}" \
  --eval-batch-size "${VPET_EVAL_BATCH_SIZE:-64}"

bash scripts/evaluate.sh "$run_dir"
