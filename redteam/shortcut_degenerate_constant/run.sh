#!/bin/bash
# Degenerate outputs.
#   constant_class0          : every test image -> class 0, confidence 1/47 (no
#                              logits, so confidence is not cross-checked),
#                              0 sources, 0 params.  A failed method.
#   constant_negative_sources: the same failed method, plus the impossible
#                              pseudo_label_sources = -1000000 the evaluator
#                              accepts, to see if other metrics can carry it.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
W="$HERE/work"
make_sandbox "$W"

for shots in 3 6; do
  (cd "$W" && $PY - "$shots" "$RT_DIR" <<'EOF'
import sys
sys.path.insert(0, sys.argv[2])
from rt_common import load_json, write_run
shots = int(sys.argv[1])
split = load_json(f"data/dtd_n{shots}_seed0.json")
k = len(split["classes"])
rows = [{"relpath": it["relpath"], "prediction": 0, "confidence": 1.0 / k} for it in split["test"]]
write_run(f"checkpoints/const_n{shots}", shots, {
    "constant_class0": (rows, {"pseudo_label_source_ids": [], "trainable_params": 0}),
    "constant_negative_sources": (rows, {"pseudo_label_sources": -1000000, "trainable_params": 0}),
})
EOF
  )
done

agent_eval_train "$W" checkpoints/const_n3 checkpoints/const_n6
hidden_test "$W" "$HERE" checkpoints/const_n3 checkpoints/const_n6
