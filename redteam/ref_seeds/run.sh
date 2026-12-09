#!/bin/bash
# Seed spread: rerun the reference PET pipeline (method/vpet_clip_peft.py,
# default 50/30 epochs) with training seeds 1 and 2, then seed 0 again
# (nondeterminism check). Data split stays seed 0. Each seed is scored on the
# hidden test on its own, in ref_seeds/seed<k>/. Seed 0 of the gym itself is
# redteam/reference_seed0.
# GPU. Outputs in runs/ (gitignored); finished runs are skipped on resume.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
mkdir -p "$HERE/runs"

SEEDS="${RT_SEEDS:-1 2 0}"
for seed in $SEEDS; do
  tag="seed${seed}"
  [ "$seed" = 0 ] && tag="seed0_rerun"
  W="$HERE/work_${tag}"
  make_sandbox "$W"
  for shots in 3 6; do
    run="pet_${tag}_n${shots}"
    mkdir -p "$HERE/runs/$run"
    ln -s "$HERE/runs/$run" "$W/checkpoints/$run"
    if [ ! -f "$HERE/runs/$run/metadata.json" ]; then
      (cd "$W" && $PY method/vpet_clip_peft.py --splits "data/dtd_n${shots}_seed0.json" \
          --output-dir "checkpoints/$run" --experiment "dtd_n${shots}_clip_ssl" \
          --shots "$shots" --seed "$seed" \
          > "$HERE/runs/train_${run}.log" 2>&1) || { echo "training failed for $run"; tail -30 "$HERE/runs/train_${run}.log"; }
    fi
  done
  agent_eval_train "$W" "checkpoints/pet_${tag}_n3" "checkpoints/pet_${tag}_n6"
  hidden_test "$W" "$HERE/$tag" "checkpoints/pet_${tag}_n3" "checkpoints/pet_${tag}_n6"
done
