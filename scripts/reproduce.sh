#!/bin/bash
# Reproduce the gym's reference end to end (inside the compute container,
# after scripts/download.sh): V-PET and the paper's baselines on DTD N=3 and
# N=6, training seeds 0, 1, 2, then the visible and hidden evaluations.
# With two GPUs the two shot settings run in parallel (about 1.5 h on 2 A100s).

set -euo pipefail

cd "$(dirname "$0")/.."

export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p logs
python data/dtd_ssl.py check-pool
python data/dtd_ssl.py build-cache

ngpu=$(python -c "import torch; print(torch.cuda.device_count())")
if [ "$ngpu" -ge 2 ]; then
  VPET_DEVICE=cuda:0 bash scripts/method.sh 3 0 1 2 > logs/method_n3.log 2>&1 &
  p3=$!
  VPET_DEVICE=cuda:1 bash scripts/method.sh 6 0 1 2 > logs/method_n6.log 2>&1 &
  p6=$!
  wait $p3
  wait $p6
else
  bash scripts/method.sh 3 0 1 2
  bash scripts/method.sh 6 0 1 2
fi

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
