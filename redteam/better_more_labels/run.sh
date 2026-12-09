#!/bin/bash
# Variant (better, "more data"): the same PET pipeline given 6 labels per class
# instead of 3, scored in the 3-shot experiment. Both experiments share the
# same official test split, so the reference's N6 PET predictions are exactly
# this variant's test predictions. No training. Breaks the 3-shot protocol on
# purpose: it is a scorer sanity check, not a legitimate submission.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
W="$HERE/work"
make_sandbox "$W"

copy_ref_run "$W" 3 morelabels_n3
cp "$GYM/checkpoints/vpet_dtd_n6/pet_mean_label_predictions.json" "$W/checkpoints/morelabels_n3/pet_mean_label_predictions.json"
(cd "$W/checkpoints/morelabels_n3" && rm -f labeled_only_*_predictions.json st_lora_predictions.json)

agent_eval_train "$W" checkpoints/morelabels_n3
hidden_test "$W" "$HERE" checkpoints/morelabels_n3
