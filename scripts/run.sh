#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

if [ ! -d data/downloads/dtd ] || \
   [ ! -s data/downloads/clip-vit-base-patch16/pytorch_model.bin ] || \
   [ ! -s data/downloads/vit-base-patch16-224-in21k/pytorch_model.bin ]; then
  echo "Required data/model files are missing. Run scripts/download.sh on the login node before submitting." >&2
  exit 2
fi

python - <<'PY'
import torch, transformers
print("python import check ok")
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
PY

export VPET_TEACHER_EPOCHS="${VPET_TEACHER_EPOCHS:-50}"
export VPET_STUDENT_EPOCHS="${VPET_STUDENT_EPOCHS:-30}"
export VPET_BATCH_SIZE="${VPET_BATCH_SIZE:-32}"
export VPET_EVAL_BATCH_SIZE="${VPET_EVAL_BATCH_SIZE:-64}"

has_pet_run() {
  run_dir="$1"
  test -s "$run_dir/metadata.json" &&
  test -s "$run_dir/labeled_only_lora_predictions.json" &&
  test -s "$run_dir/labeled_only_adapter_predictions.json" &&
  test -s "$run_dir/st_lora_predictions.json" &&
  test -s "$run_dir/pet_mean_label_predictions.json"
}

if ! has_pet_run checkpoints/vpet_dtd_n3; then
  bash scripts/method.sh 3
fi
if ! has_pet_run checkpoints/vpet_dtd_n6; then
  bash scripts/method.sh 6
fi
bash scripts/vfm_ensemble.sh 3
bash scripts/evaluate.sh checkpoints/vpet_dtd_n3 checkpoints/vpet_dtd_n6 checkpoints/vfm_ensemble_dtd_n3
python validate.py --compare
