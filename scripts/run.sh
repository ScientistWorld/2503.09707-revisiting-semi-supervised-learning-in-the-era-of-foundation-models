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

if [ ! -d data/downloads/dtd ] || [ ! -s data/downloads/clip-vit-base-patch16/pytorch_model.bin ]; then
  echo "Required data/model files are missing. Run scripts/download.sh on the login node before submitting." >&2
  exit 2
fi

python - <<'PY'
import torch, transformers
print("python import check ok")
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("transformers", transformers.__version__)
PY

export VPET_BACKEND="${VPET_BACKEND:-peft}"
export VPET_TEACHER_EPOCHS="${VPET_TEACHER_EPOCHS:-50}"
export VPET_STUDENT_EPOCHS="${VPET_STUDENT_EPOCHS:-30}"
export VPET_BATCH_SIZE="${VPET_BATCH_SIZE:-32}"
export VPET_EVAL_BATCH_SIZE="${VPET_EVAL_BATCH_SIZE:-64}"

if [ ! -s checkpoints/vpet_dtd_n3/metadata.json ]; then
  bash scripts/method.sh 3
fi
bash scripts/method.sh 6
bash scripts/evaluate.sh checkpoints/vpet_dtd_n3 checkpoints/vpet_dtd_n6
python validate.py --compare
