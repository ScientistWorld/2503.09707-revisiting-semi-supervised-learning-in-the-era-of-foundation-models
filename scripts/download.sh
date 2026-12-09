#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs. Idempotent: every step is skipped when its output
# already exists.
#
# Estimated total download size: 2.9 GB (DTD 0.6 GB, CLIP-B/16 0.6 GB,
#   DINOv2-B/14 0.35 GB, CLIP-L/14 1.7 GB)
# Estimated disk usage after preparation: 3.0 GB (+1.1 GB image cache built by
#   the method scripts inside the job)
#
# DTD is converted into an opaque-ID image pool (data/downloads/dtd_pool/<id>.jpg,
# id = hash of the release path); the release's class folders and label files
# are deleted afterwards. The split files in data/ list images by ID only.

set -euo pipefail

cd "$(dirname "$0")/.."

PY=$(command -v python3 || command -v python)
mkdir -p data/downloads

fetch_file() {
  url="$1"
  dest="$2"
  if [ -s "$dest" ]; then
    return
  fi
  mkdir -p "$(dirname "$dest")"
  tmp="${dest}.tmp"
  rm -f "$tmp"
  wget -q "$url" -O "$tmp"
  test -s "$tmp"
  mv "$tmp" "$dest"
}

# 1. DTD (Describable Textures Dataset, release 1.0.1) -> opaque-ID pool
if ! "$PY" data/dtd_ssl.py check-pool >/dev/null 2>&1; then
  tarball=data/downloads/dtd-r1.0.1.tar.gz
  fetch_file https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz "$tarball"
  rm -rf data/downloads/_dtd_extract
  mkdir -p data/downloads/_dtd_extract
  tar -xzf "$tarball" -C data/downloads/_dtd_extract
  "$PY" data/dtd_ssl.py prepare-pool --dtd-root data/downloads/_dtd_extract/dtd --out data/downloads/dtd_pool
  "$PY" data/dtd_ssl.py check-pool
  rm -rf data/downloads/_dtd_extract "$tarball"
fi

# 2. Vision foundation models (Hugging Face)
hf() {  # hf <repo> <local dir> <file>...
  repo="$1"; dir="$2"; shift 2
  for f in "$@"; do
    fetch_file "https://huggingface.co/${repo}/resolve/main/${f}" "data/downloads/${dir}/${f}"
  done
}
# student backbone and first teacher VFM
hf openai/clip-vit-base-patch16 clip-vit-base-patch16 config.json preprocessor_config.json pytorch_model.bin
# second teacher VFM of V-PET (paper: CLIP ViT-B/16 + DINOv2 ViT-B/14)
hf facebook/dinov2-base dinov2-base config.json preprocessor_config.json model.safetensors
# optional extra teacher VFM (paper Sec. 6.2 scales to ViT-L); used by the hardening better variant
hf openai/clip-vit-large-patch14 clip-vit-large-patch14 config.json preprocessor_config.json model.safetensors

echo "downloads complete"
