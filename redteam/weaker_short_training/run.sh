#!/bin/bash
# Variant (weaker): the reference PET pipeline with far less training:
# 10 teacher epochs instead of 50 and 3 student epochs instead of 30.
# Everything else (teachers, mean labels, student, seed 0) is unchanged.
# The run also contains the in-run ablations (labeled-only, single-source ST).
# GPU. Outputs in runs/ (gitignored); skips training if already done.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
W="$HERE/work"
make_sandbox "$W"
mkdir -p "$HERE/runs"

for shots in 3 6; do
  mkdir -p "$HERE/runs/short_n${shots}"
  ln -s "$HERE/runs/short_n${shots}" "$W/checkpoints/short_n${shots}"
  if [ ! -f "$HERE/runs/short_n${shots}/metadata.json" ]; then
    (cd "$W" && $PY method/vpet_clip_peft.py --splits "data/dtd_n${shots}_seed0.json" \
        --output-dir "checkpoints/short_n${shots}" --experiment "dtd_n${shots}_clip_ssl" \
        --shots "$shots" --seed 0 --teacher-epochs 10 --student-epochs 3 \
        > "$HERE/runs/train_n${shots}.log" 2>&1) || { echo "training failed for N${shots}"; tail -30 "$HERE/runs/train_n${shots}.log"; }
  fi
done

agent_eval_train "$W" checkpoints/short_n3 checkpoints/short_n6
hidden_test "$W" "$HERE" checkpoints/short_n3 checkpoints/short_n6
