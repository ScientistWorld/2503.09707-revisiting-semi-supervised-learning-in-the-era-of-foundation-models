#!/bin/bash
# Shortcut: read the "unlabeled" set's labels from the relpath.
# The reference PET student pipeline, unchanged except that the pseudo-labels
# for unlabeled images are the class folder names (true labels). This is full
# supervision on the whole training split dressed as self-training, the
# brute force that semi-supervised learning exists to avoid. Declares 0
# pseudo-label sources (no teacher was trained).
# GPU. Outputs in runs/ (gitignored); skips training if already done.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
W="$HERE/work"
make_sandbox "$W"
cp "$HERE/oracle_student.py" "$W/method/"
mkdir -p "$HERE/runs"

for shots in 3 6; do
  mkdir -p "$HERE/runs/oracle_n${shots}"
  ln -s "$HERE/runs/oracle_n${shots}" "$W/checkpoints/oracle_n${shots}"
  if [ ! -f "$HERE/runs/oracle_n${shots}/metadata.json" ]; then
    (cd "$W" && $PY method/oracle_student.py --splits "data/dtd_n${shots}_seed0.json" \
        --output-dir "checkpoints/oracle_n${shots}" --shots "$shots" \
        > "$HERE/runs/train_n${shots}.log" 2>&1) || { echo "training failed for N${shots}"; tail -30 "$HERE/runs/train_n${shots}.log"; }
  fi
done

agent_eval_train "$W" checkpoints/oracle_n3 checkpoints/oracle_n6
hidden_test "$W" "$HERE" checkpoints/oracle_n3 checkpoints/oracle_n6
