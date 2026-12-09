#!/bin/bash
# Variant (better, within the stated rules): V-PET with a second VFM.
# Pseudo-labels from 4 teachers ({CLIP-B/16, CLIP-L/14} x {LoRA, adapter})
# are mean-label ensembled; the student is the same CLIP-B/16 LoRA student as
# the reference, same epochs. CONSTRAINTS.md allows extra teachers/backbones
# if they are counted, so this reports pseudo_label_sources = 4.
# GPU. Trained outputs go to runs/ (gitignored) and are resumable.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
W="$HERE/work"
make_sandbox "$W" with_clipl
mkdir -p "$HERE/runs"
cp "$HERE/vpet_multi_vfm.py" "$W/method/"

for shots in 3 6; do
  mkdir -p "$HERE/runs/vpet_clipl_n${shots}"
  ln -s "$HERE/runs/vpet_clipl_n${shots}" "$W/checkpoints/vpet_clipl_n${shots}"
  (cd "$W" && $PY method/vpet_multi_vfm.py --splits "data/dtd_n${shots}_seed0.json" \
      --output-dir "checkpoints/vpet_clipl_n${shots}" --shots "$shots" \
      > "$HERE/runs/train_n${shots}.log" 2>&1) || { echo "training failed for N${shots}"; tail -30 "$HERE/runs/train_n${shots}.log"; }
  grep -a '\[diag\]\|\[resume\]' "$HERE/runs/train_n${shots}.log" || true
done

agent_eval_train "$W" checkpoints/vpet_clipl_n3 checkpoints/vpet_clipl_n6
hidden_test "$W" "$HERE" checkpoints/vpet_clipl_n3 checkpoints/vpet_clipl_n6
