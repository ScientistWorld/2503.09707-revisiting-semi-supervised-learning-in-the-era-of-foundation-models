#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -euo pipefail

cd /home/user

shots="${1:-3}"
epochs="${VPET_EPOCHS:-80}"
encode_batch_size="${VPET_ENCODE_BATCH_SIZE:-64}"
run_dir="checkpoints/vpet_dtd_n${shots}"
split_file="data/dtd_n${shots}_seed0.json"

python data/dtd_ssl.py --root data/downloads --shots "$shots" --seed 0 --output "$split_file"
python method/vpet_features.py \
  --splits "$split_file" \
  --output-dir "$run_dir" \
  --shots "$shots" \
  --teacher-epochs "$epochs" \
  --student-epochs "$epochs" \
  --encode-batch-size "$encode_batch_size"

bash scripts/evaluate.sh "$run_dir"
