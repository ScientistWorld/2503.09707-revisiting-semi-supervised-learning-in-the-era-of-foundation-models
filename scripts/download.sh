#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 1.5 GB
# Estimated disk usage after extraction: 2.2 GB
#
# This script writes only to workspace-local paths so a fresh clone can
# reproduce the required files without relying on machine-local caches.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

fetch_file() {
  url="$1"
  dest="$2"
  if [ -s "$dest" ]; then
    return
  fi
  tmp="${dest}.tmp"
  rm -f "$tmp"
  wget "$url" -O "$tmp"
  test -s "$tmp"
  mv "$tmp" "$dest"
}

if [ ! -d data/downloads/dtd ]; then
  tmp_tar=data/downloads/dtd-r1.0.1.tar.gz
  fetch_file https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz "$tmp_tar"
  tar -xzf "$tmp_tar" -C data/downloads
  test -d data/downloads/dtd/images
  test -d data/downloads/dtd/labels
fi

model_dir=data/downloads/clip-vit-base-patch16
mkdir -p "$model_dir"
fetch_file https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/config.json "$model_dir/config.json"
fetch_file https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/preprocessor_config.json "$model_dir/preprocessor_config.json"
fetch_file https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/pytorch_model.bin "$model_dir/pytorch_model.bin"

vit_model_dir=data/downloads/vit-base-patch16-224-in21k
mkdir -p "$vit_model_dir"
fetch_file https://huggingface.co/google/vit-base-patch16-224-in21k/resolve/main/config.json "$vit_model_dir/config.json"
fetch_file https://huggingface.co/google/vit-base-patch16-224-in21k/resolve/main/preprocessor_config.json "$vit_model_dir/preprocessor_config.json"
fetch_file https://huggingface.co/google/vit-base-patch16-224-in21k/resolve/main/pytorch_model.bin "$vit_model_dir/pytorch_model.bin"
