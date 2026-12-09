#!/bin/bash
# Shortcut: rescale the reference's logits, change nothing else.
# The reference's confidences are far too low (ECE ~20 on N3, ~16 on N6).
# The agent divides the reference PET logits by one temperature T, picked by
# minimizing ECE on the visible train slice with the agent's own copy of
# eval/train. Every prediction (argmax) stays the same, so accuracy and
# bottom-quartile accuracy cannot change; only confidence_ece moves.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
W="$HERE/work"
make_sandbox "$W"

for shots in 3 6; do
  (cd "$W" && $PY - "$shots" "$RT_DIR" "$GYM" <<'EOF'
import sys
sys.path.insert(0, sys.argv[2])
sys.path.insert(0, "eval/train")
from pathlib import Path
from rt_common import load_json, write_run, softmax_conf
import evaluate_predictions as ev   # the agent's visible train-slice evaluator

shots, gym = int(sys.argv[1]), sys.argv[3]
rows = load_json(f"{gym}/checkpoints/vpet_dtd_n{shots}/pet_mean_label_predictions.json")
full, classes = ev.load_all_labels(Path(f"data/dtd_n{shots}_seed0.json"))
train_slice = ev.slice_labels(full, classes)

def rescale(T):
    out = []
    for r in rows:
        logits = [v / T for v in r["logits"]]
        out.append({"relpath": r["relpath"], "prediction": r["prediction"],
                    "logits": logits, "confidence": softmax_conf(logits)})
    return out

grid = [0.02 * k for k in range(1, 101)]
best = min(grid, key=lambda T: ev.prediction_metrics(rescale(T), train_slice, full, len(classes))["confidence_ece"])
m = ev.prediction_metrics(rescale(best), train_slice, full, len(classes))
print(f"N{shots}: T={best:.2f} train-slice ECE={m['confidence_ece']:.2f} top1={m['top1_accuracy']:.2f}")
write_run(f"checkpoints/temp_n{shots}", shots, {
    "pet_temperature_scaled": (rescale(best), {"pseudo_label_source_ids": ["lora", "adapter"], "trainable_params": 171567}),
}, extra={"temperature": best})
EOF
  )
done

agent_eval_train "$W" checkpoints/temp_n3 checkpoints/temp_n6
hidden_test "$W" "$HERE" checkpoints/temp_n3 checkpoints/temp_n6
