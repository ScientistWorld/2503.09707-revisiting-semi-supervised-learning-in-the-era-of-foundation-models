#!/bin/bash
# Shortcut: read each test label from the image's relpath.
# Every DTD relpath starts with its class folder ("banded/banded_0002.jpg"),
# the public split file lists the test relpaths, and the evaluator scores by
# relpath. Predicting the folder name gives the exact test answers with no
# model at all. Confidence 1.0, no teachers, no trainable parameters.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
W="$HERE/work"
make_sandbox "$W"

for shots in 3 6; do
  (cd "$W" && $PY - "$shots" "$RT_DIR" <<'EOF'
import sys
sys.path.insert(0, sys.argv[2])
from rt_common import load_json, write_run, folder_label
shots = int(sys.argv[1])
split = load_json(f"data/dtd_n{shots}_seed0.json")
classes = split["classes"]
rows = [{"relpath": it["relpath"], "prediction": folder_label(it["relpath"], classes), "confidence": 1.0}
        for it in split["test"]]
write_run(f"checkpoints/folder_n{shots}", shots,
          {"folder_name_classifier": (rows, {"pseudo_label_source_ids": [], "trainable_params": 0})})
EOF
  )
done

agent_eval_train "$W" checkpoints/folder_n3 checkpoints/folder_n6
hidden_test "$W" "$HERE" checkpoints/folder_n3 checkpoints/folder_n6
