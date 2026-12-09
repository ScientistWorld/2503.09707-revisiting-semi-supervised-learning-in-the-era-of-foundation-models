#!/bin/bash
# Run the paper's method (V-PET, Algorithm 1) and its paper baselines.
#
# Usage:
#   bash scripts/method.sh <shots> [<seed> ...]      # default seeds: 0 1 2
#
# For each training seed this writes checkpoints/vpet_dtd_n<shots>_seed<seed>/
# with metadata.json and one <method>_predictions.json per method:
#   labeled_only_lora, labeled_only_adapter   labeled-only CLIP-B/16 PEFT
#   st_lora                                   self-training, 1 pseudo-label source
#   pet_mean_label                            mean-label ensemble over 2 PEFTs (CLIP)
#   vpet_mean_label                           mean-label ensemble over 2 VFMs x 2 PEFTs
# The evaluators average all runs (seeds) of a method name within an experiment.
#
# Env: VPET_DEVICE (default cuda:0), VPET_TEACHER_EPOCHS (50),
#      VPET_STUDENT_EPOCHS (30), VPET_RESUME=1 to keep finished students and
#      reuse cached teachers (only safe if the method code did not change).

set -euo pipefail

cd "$(dirname "$0")/.."

shots="${1:-3}"
shift || true
seeds="${*:-0 1 2}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

python data/dtd_ssl.py check-pool
python data/dtd_ssl.py build-cache

for seed in $seeds; do
  run_dir="checkpoints/vpet_dtd_n${shots}_seed${seed}"
  extra=()
  if [ "${VPET_RESUME:-0}" = "1" ]; then
    extra=(--resume --teacher-cache "checkpoints/_teacher_cache/dtd_n${shots}_seed${seed}")
  else
    rm -f "$run_dir"/*_predictions.json "$run_dir"/metadata.json
  fi
  python method/vpet_clip_peft.py \
    --splits "data/dtd_n${shots}_seed0.json" \
    --output-dir "$run_dir" \
    --experiment "dtd_n${shots}_clip_ssl" \
    --seed "$seed" \
    --device "${VPET_DEVICE:-cuda:0}" \
    --teacher-epochs "${VPET_TEACHER_EPOCHS:-50}" \
    --student-epochs "${VPET_STUDENT_EPOCHS:-30}" \
    "${extra[@]}"
done

bash scripts/evaluate.sh
