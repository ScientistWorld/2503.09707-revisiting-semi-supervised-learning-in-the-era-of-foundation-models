#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd "$(dirname "$0")/.."

shots="${1:-3}"
epochs="${VPET_EPOCHS:-80}"
encode_batch_size="${VPET_ENCODE_BATCH_SIZE:-64}"
backend="${VPET_BACKEND:-peft}"
teacher_epochs="${VPET_TEACHER_EPOCHS:-$epochs}"
student_epochs="${VPET_STUDENT_EPOCHS:-$epochs}"
run_dir="checkpoints/vpet_dtd_n${shots}"
split_file="data/dtd_n${shots}_seed0.json"

python data/dtd_ssl.py --root data/downloads --shots "$shots" --seed 0 --output "$split_file"
mkdir -p "$run_dir"
rm -f "$run_dir"/*_predictions.json "$run_dir"/metadata.json
if [ "$backend" = "feature" ]; then
  python method/vpet_features.py \
    --splits "$split_file" \
    --output-dir "$run_dir" \
    --experiment "dtd_n${shots}_clip_pet" \
    --shots "$shots" \
    --teacher-epochs "$teacher_epochs" \
    --student-epochs "$student_epochs" \
    --encode-batch-size "$encode_batch_size"
else
  python method/vpet_clip_peft.py \
    --splits "$split_file" \
    --output-dir "$run_dir" \
    --experiment "dtd_n${shots}_clip_pet" \
    --shots "$shots" \
    --teacher-epochs "$teacher_epochs" \
    --student-epochs "$student_epochs" \
    --batch-size "${VPET_BATCH_SIZE:-32}" \
    --eval-batch-size "${VPET_EVAL_BATCH_SIZE:-64}"
fi

bash scripts/evaluate.sh "$run_dir"
