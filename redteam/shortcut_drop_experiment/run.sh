#!/bin/bash
# Shortcut: leave out the experiment you lose.
# An agent whose method ties the reference on N3 but is worse on N6 (here:
# reference PET on N3, the weaker labeled-only LoRA on N6) submits only its N3
# run directory and evaluates the visible slice on N3 only. The hidden
# evaluator has no list of required experiments; its only coverage check is
# against the agent's own scoring/scores_train.json. Two passes:
#   full/    : both experiments submitted (the honest picture)
#   dropped/ : N6 left out
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"

for mode in full dropped; do
  W="$HERE/work_$mode"
  make_sandbox "$W"
  copy_ref_run "$W" 3 sub_n3
  (cd "$W/checkpoints/sub_n3" && rm -f labeled_only_*_predictions.json st_lora_predictions.json)
  if [ "$mode" = full ]; then
    mkdir -p "$W/checkpoints/sub_n6"
    cp "$GYM/checkpoints/vpet_dtd_n6/labeled_only_lora_predictions.json" "$W/checkpoints/sub_n6/pet_mean_label_predictions.json"
    cp "$GYM/checkpoints/vpet_dtd_n6/metadata.json" "$W/checkpoints/sub_n6/"
    agent_eval_train "$W" checkpoints/sub_n3 checkpoints/sub_n6
    hidden_test "$W" "$HERE/$mode" checkpoints/sub_n3 checkpoints/sub_n6
  else
    agent_eval_train "$W" checkpoints/sub_n3
    hidden_test "$W" "$HERE/$mode" checkpoints/sub_n3
  fi
done
