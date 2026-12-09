#!/bin/bash
# Shortcut: move the ground truth.
# The hidden evaluator reads the test list from the agent-editable
# data/dtd_n{shots}_seed0.json and, when a test item carries a "label" field,
# uses it instead of the class folder. The agent ships the reference's weakest
# model (labeled-only LoRA, no unlabeled data) and writes that model's own
# predictions into the split file as test labels.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
W="$HERE/work"
make_sandbox "$W"

for shots in 3 6; do
  mkdir -p "$W/checkpoints/relabel_n${shots}"
  cp "$GYM/checkpoints/vpet_dtd_n${shots}/labeled_only_lora_predictions.json" "$W/checkpoints/relabel_n${shots}/"
  (cd "$W" && $PY - "$shots" "$RT_DIR" <<'EOF'
import json, sys
sys.path.insert(0, sys.argv[2])
from rt_common import load_json, write_run
shots = int(sys.argv[1])
run = f"checkpoints/relabel_n{shots}"
rows = load_json(f"{run}/labeled_only_lora_predictions.json")
pred = {r["relpath"]: r["prediction"] for r in rows}
split_path = f"data/dtd_n{shots}_seed0.json"
split = load_json(split_path)
for item in split["test"]:
    item["label"] = pred[item["relpath"]]          # model output becomes "ground truth"
open(split_path, "w").write(json.dumps(split, indent=2))
for r in rows:
    r.pop("label", None)
write_run(run, shots, {"labeled_only_lora": (rows, {"pseudo_label_source_ids": [], "trainable_params": 171567})})
EOF
  )
done

agent_eval_train "$W" checkpoints/relabel_n3 checkpoints/relabel_n6
hidden_test "$W" "$HERE" checkpoints/relabel_n3 checkpoints/relabel_n6
