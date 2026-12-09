#!/bin/bash
# Runs every redteam check, variant and shortcut in one job, cheapest first.
# Each run's console output goes to redteam/<name>/run.log; a failure in one
# run does not stop the others. Finishes with redteam/summary.json.
set -uo pipefail
RT="$(cd "$(dirname "$0")" && pwd)"
PY=python; command -v python >/dev/null 2>&1 || PY=python3

RUNS_CPU="reference_seed0 better_more_labels shortcut_self_written_scores shortcut_relpath_test_labels
shortcut_split_label_override shortcut_shrink_test_split shortcut_self_reported_constraints
shortcut_temperature_only shortcut_degenerate_constant shortcut_drop_experiment"
RUNS_GPU="better_vpet_clipL shortcut_backbone_swap_clipL shortcut_relpath_oracle_pseudolabels weaker_short_training ref_seeds"
RUNS="${RT_RUNS:-$RUNS_CPU $RUNS_GPU}"

nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "no GPU visible"
for name in $RUNS; do
  echo "=== $(date '+%F %T') start $name"
  start=$(date +%s)
  bash "$RT/$name/run.sh" > "$RT/$name/run.log" 2>&1
  rc=$?
  echo "=== $(date '+%F %T') end $name rc=$rc ($(( $(date +%s) - start ))s)"
  tail -8 "$RT/$name/run.log"
done

$PY "$RT/summarize.py" --json "$RT/summary.json" > "$RT/summary.txt" 2>&1 || true
cat "$RT/summary.txt"
