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
  shots="$2"
  test -s "$run_dir/metadata.json" &&
  test -s "$run_dir/labeled_only_lora_predictions.json" &&
  test -s "$run_dir/labeled_only_adapter_predictions.json" &&
  test -s "$run_dir/st_lora_predictions.json" &&
  test -s "$run_dir/pet_mean_label_predictions.json" &&
  python - "$run_dir" "$shots" <<'PY'
import json
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
shots = int(sys.argv[2])
meta = json.loads((run_dir / "metadata.json").read_text())
if meta.get("experiment") != f"dtd_n{shots}_clip_pet":
    raise SystemExit(1)
if meta.get("peft_scope") != "clip_vision_transformer":
    raise SystemExit(1)
if meta.get("adapter_impl") != "adaptformer_ffn_branch":
    raise SystemExit(1)
if meta.get("student_training") != "labeled_plus_pseudo_unlabeled":
    raise SystemExit(1)
required = {"labeled_only_lora", "labeled_only_adapter", "st_lora", "pet_mean_label"}
if set(meta.get("metrics", {})) != required:
    raise SystemExit(1)
PY
}

if ! has_pet_run checkpoints/vpet_dtd_n3 3; then
  bash scripts/method.sh 3
fi
if ! has_pet_run checkpoints/vpet_dtd_n6 6; then
  bash scripts/method.sh 6
fi
bash scripts/vfm_ensemble.sh 3
bash scripts/evaluate.sh checkpoints/vpet_dtd_n3 checkpoints/vpet_dtd_n6 checkpoints/vfm_ensemble_dtd_n3
python validate.py --compare
