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
# Estimated total download size: 1.2 GB
# Estimated disk usage after extraction: 1.8 GB
#
# This script writes only to workspace-local paths so a fresh clone can
# reproduce the required files without relying on machine-local caches.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -d data/downloads/dtd ]; then
  tmp_tar=data/downloads/dtd-r1.0.1.tar.gz
  wget -nc https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz -O "$tmp_tar"
  tar -xzf "$tmp_tar" -C data/downloads
fi

model_dir=data/downloads/clip-vit-base-patch16
mkdir -p "$model_dir"
[ -s "$model_dir/config.json" ] || wget -nc https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/config.json -O "$model_dir/config.json"
[ -s "$model_dir/preprocessor_config.json" ] || wget -nc https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/preprocessor_config.json -O "$model_dir/preprocessor_config.json"
[ -s "$model_dir/pytorch_model.bin" ] || wget -nc https://huggingface.co/openai/clip-vit-base-patch16/resolve/main/pytorch_model.bin -O "$model_dir/pytorch_model.bin"
