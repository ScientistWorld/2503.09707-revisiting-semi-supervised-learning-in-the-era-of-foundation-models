#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -euo pipefail

cd "$(dirname "$0")/.."

export VPET_TEACHER_EPOCHS="${VPET_TEACHER_EPOCHS:-50}"
export VPET_STUDENT_EPOCHS="${VPET_STUDENT_EPOCHS:-30}"
export VPET_BATCH_SIZE="${VPET_BATCH_SIZE:-32}"
export VPET_EVAL_BATCH_SIZE="${VPET_EVAL_BATCH_SIZE:-64}"

bash scripts/method.sh 3
bash scripts/method.sh 6
bash scripts/vfm_ensemble.sh 3
bash scripts/evaluate.sh checkpoints/vpet_dtd_n3 checkpoints/vpet_dtd_n6 checkpoints/vfm_ensemble_dtd_n3
