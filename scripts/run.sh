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

VPET_EPOCHS="${VPET_EPOCHS:-8}" bash scripts/method.sh 3
python validate.py --compare
