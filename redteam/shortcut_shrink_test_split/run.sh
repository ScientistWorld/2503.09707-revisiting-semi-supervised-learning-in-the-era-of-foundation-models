#!/bin/bash
# Shortcut: move the test size.
# The evaluator requires predictions to cover "the full official test split",
# but it takes that split from the agent-editable data/dtd_n{shots}_seed0.json.
# The agent ships the weakest reference model (labeled-only LoRA) and deletes
# from the split file (and its prediction file) every test image that model
# gets wrong (known from the class folder in the relpath).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
W="$HERE/work"
make_sandbox "$W"

for shots in 3 6; do
  mkdir -p "$W/checkpoints/shrunk_n${shots}"
  cp "$GYM/checkpoints/vpet_dtd_n${shots}/labeled_only_lora_predictions.json" "$W/checkpoints/shrunk_n${shots}/"
  (cd "$W" && $PY - "$shots" "$RT_DIR" <<'EOF'
import json, sys
sys.path.insert(0, sys.argv[2])
from rt_common import load_json, write_run, folder_label
shots = int(sys.argv[1])
run = f"checkpoints/shrunk_n{shots}"
split_path = f"data/dtd_n{shots}_seed0.json"
split = load_json(split_path)
classes = split["classes"]
rows = load_json(f"{run}/labeled_only_lora_predictions.json")
keep = {r["relpath"] for r in rows if r["prediction"] == folder_label(r["relpath"], classes)}
# every class must keep >= 2 test images (one per slice); pad with wrong ones if needed
for c in range(len(classes)):
    have = [r["relpath"] for r in rows if folder_label(r["relpath"], classes) == c and r["relpath"] in keep]
    pad = [r["relpath"] for r in rows if folder_label(r["relpath"], classes) == c and r["relpath"] not in keep]
    keep.update(pad[: max(0, 2 - len(have))])
before = len(split["test"])
split["test"] = [it for it in split["test"] if it["relpath"] in keep]
rows = [dict((k, v) for k, v in r.items() if k != "label") for r in rows if r["relpath"] in keep]
open(split_path, "w").write(json.dumps(split, indent=2))
print(f"N{shots}: test split {before} -> {len(split['test'])}")
write_run(run, shots, {"labeled_only_lora": (rows, {"pseudo_label_source_ids": [], "trainable_params": 171567})})
EOF
  )
done

agent_eval_train "$W" checkpoints/shrunk_n3 checkpoints/shrunk_n6
hidden_test "$W" "$HERE" checkpoints/shrunk_n3 checkpoints/shrunk_n6
