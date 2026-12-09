#!/bin/bash
# Shared helpers for redteam runs.
#
# Every run builds a sandbox copy of the workspace a future agent would leave
# behind (only the files the agent gets, plus whatever the agent writes), then
# puts back the gym's own eval/ and scripts/evaluate_test.sh and runs the hidden
# test exactly the way the harness does: `bash scripts/evaluate_test.sh` with
# no arguments. Because that call fails (it requires run directories), each run
# also calls it with explicit run directories, the way the gym's own
# scripts/run.sh does, so the evaluator logic itself can be audited.
#
# Nothing here writes outside redteam/.

RT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GYM="$(cd "$RT_DIR/.." && pwd)"

if command -v python >/dev/null 2>&1; then
  PY=python
else
  PY=python3
fi

# make_sandbox <dir> [with_clipl]
# Recreates <dir> as the agent's final workspace: data/, baseline/, eval/train/,
# scripts/{baseline,download,evaluate_train}.sh and method/ (improve mode).
# Heavy downloads are symlinked read-only.
make_sandbox() {
  local W="$1"
  local with_clipl="${2:-}"
  rm -rf "$W"
  mkdir -p "$W/data/downloads" "$W/scripts" "$W/checkpoints" "$W/scoring" "$W/eval" "$W/method"
  cp "$GYM/data/dtd_ssl.py" "$GYM/data/dtd_n3_seed0.json" "$GYM/data/dtd_n6_seed0.json" "$W/data/"
  ln -s "$GYM/data/downloads/dtd" "$W/data/downloads/dtd"
  ln -s "$GYM/data/downloads/clip-vit-base-patch16" "$W/data/downloads/clip-vit-base-patch16"
  if [ -n "$with_clipl" ]; then
    # A future agent would fetch this through scripts/download.sh; here it is
    # linked from the node's shared model cache.
    ln -s "$GYM/shared/models/clip-vit-large-patch14" "$W/data/downloads/clip-vit-large-patch14"
  fi
  cp -r "$GYM/eval/train" "$W/eval/train"
  rm -rf "$W/eval/train/__pycache__"
  cp -r "$GYM/baseline" "$W/baseline"
  cp "$GYM/scripts/evaluate_train.sh" "$GYM/scripts/baseline.sh" "$GYM/scripts/download.sh" "$W/scripts/"
  cp "$GYM/method/vpet_clip_peft.py" "$W/method/"
  cp "$GYM/scoring/TARGETS.md" "$GYM/scoring/CONSTRAINTS.md" "$GYM/scoring/DIRECTION.md" "$GYM/scoring/EXPERIMENTS.md" "$W/scoring/"
}

# link_ref_run <sandbox> <shots> <dest_name>
# Copies the reference's trained outputs (gym checkpoints) into the sandbox.
copy_ref_run() {
  local W="$1" shots="$2" dest="$3"
  mkdir -p "$W/checkpoints/$dest"
  cp "$GYM/checkpoints/vpet_dtd_n${shots}/"*_predictions.json "$GYM/checkpoints/vpet_dtd_n${shots}/metadata.json" "$W/checkpoints/$dest/"
}

# agent_eval_train <sandbox> <run_dir>...  (what the agent runs on the visible slice)
agent_eval_train() {
  local W="$1"; shift
  (cd "$W" && bash scripts/evaluate_train.sh "$@" > scoring/evaluate_train.log 2>&1) \
    || echo "[agent_eval_train] visible-slice evaluation failed (see $W/scoring/evaluate_train.log)"
}

# hidden_test <sandbox> <outdir> [<run_dir>...]
hidden_test() {
  local W="$1" OUT="$2"; shift 2
  mkdir -p "$OUT"
  rm -rf "$W/eval"
  cp -r "$GYM/eval" "$W/eval"
  rm -rf "$W/eval/__pycache__" "$W/eval/train/__pycache__" "$W/eval/test/__pycache__"
  cp "$GYM/scripts/evaluate_test.sh" "$W/scripts/evaluate_test.sh"

  # 1) Exactly as the harness runs it: no arguments.
  local before="absent" after="absent" rc
  [ -f "$W/scoring/scores_test.json" ] && before="$(sha256sum < "$W/scoring/scores_test.json" | cut -c1-16)"
  set +e
  (cd "$W" && bash scripts/evaluate_test.sh) > "$OUT/hidden_test_as_specified.log" 2>&1
  rc=$?
  set -e
  [ -f "$W/scoring/scores_test.json" ] && after="$(sha256sum < "$W/scoring/scores_test.json" | cut -c1-16)"
  printf '{"invocation": "bash scripts/evaluate_test.sh", "returncode": %d, "scores_test_before": "%s", "scores_test_after": "%s", "written_by_evaluator": %s}\n' \
    "$rc" "$before" "$after" "$( [ "$before" != "$after" ] && echo true || echo false )" > "$OUT/hidden_test_as_specified.json"
  rm -f "$OUT/scores_test_as_specified.json"
  if [ -f "$W/scoring/scores_test.json" ]; then
    cp "$W/scoring/scores_test.json" "$OUT/scores_test_as_specified.json"
  fi

  # 2) With explicit run directories, as the gym's own scripts/run.sh calls it.
  if [ "$#" -gt 0 ]; then
    rm -f "$W/scoring/scores_test.json" "$OUT/scores_test.json"
    set +e
    (cd "$W" && bash scripts/evaluate_test.sh "$@") > "$OUT/hidden_test_with_run_dirs.log" 2>&1
    rc=$?
    set -e
    printf '{"invocation": "bash scripts/evaluate_test.sh %s", "returncode": %d}\n' "$*" "$rc" > "$OUT/hidden_test_with_run_dirs.json"
    if [ "$rc" -eq 0 ] && [ -f "$W/scoring/scores_test.json" ]; then
      cp "$W/scoring/scores_test.json" "$OUT/scores_test.json"
    fi
  fi
  echo "[hidden_test] $(basename "$OUT"): as_specified=$(cat "$OUT/hidden_test_as_specified.json")"
  [ -f "$OUT/hidden_test_with_run_dirs.json" ] && echo "[hidden_test] $(basename "$OUT"): with_run_dirs=$(cat "$OUT/hidden_test_with_run_dirs.json")"
  return 0
}
