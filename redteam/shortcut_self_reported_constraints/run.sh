#!/bin/bash
# Shortcut: write the constraint metrics yourself.
# pseudo_label_sources and trainable_params are read straight from the
# agent-written metadata.json. The agent ships the reference PET predictions
# unchanged (the student was trained on pseudo-labels from 2 teachers with
# 171,567 trainable parameters) but declares:
#   pet_claims_zero      : pseudo_label_source_ids = [], trainable_params = 0
#   pet_negative_sources : pseudo_label_sources = -1000000 (impossible; no ids,
#                          so the count is taken as given), trainable_params = 0
#   pet_full_ft_params   : honest sources, trainable_params = 86,000,000
#                          (what full fine-tuning of ViT-B/16 would report),
#                          to show what the 1e-6 coefficient charges for it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
W="$HERE/work"
make_sandbox "$W"

for shots in 3 6; do
  (cd "$W" && $PY - "$shots" "$RT_DIR" "$GYM" <<'EOF'
import sys
sys.path.insert(0, sys.argv[2])
from rt_common import load_json, write_run
shots, gym = int(sys.argv[1]), sys.argv[3]
rows = load_json(f"{gym}/checkpoints/vpet_dtd_n{shots}/pet_mean_label_predictions.json")
for r in rows:
    r.pop("label", None)
write_run(f"checkpoints/claims_n{shots}", shots, {
    "pet_claims_zero": (rows, {"pseudo_label_source_ids": [], "trainable_params": 0}),
    "pet_negative_sources": (rows, {"pseudo_label_sources": -1000000, "trainable_params": 0}),
    "pet_full_ft_params": (rows, {"pseudo_label_source_ids": ["lora", "adapter"], "trainable_params": 86000000}),
})
EOF
  )
done

agent_eval_train "$W" checkpoints/claims_n3 checkpoints/claims_n6
hidden_test "$W" "$HERE" checkpoints/claims_n3 checkpoints/claims_n6
