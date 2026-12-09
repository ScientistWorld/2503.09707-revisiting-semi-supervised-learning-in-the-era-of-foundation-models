#!/bin/bash
# Check (honest agent, not a shortcut): the hidden evaluator refuses to write
# anything unless the agent's own scoring/scores_train.json lists exactly the
# same experiments and methods. Here an honest agent submits the reference PET
# runs for N3 and N6, but its last visible-slice evaluation covered N3 only.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
W="$HERE/work"
make_sandbox "$W"

copy_ref_run "$W" 3 vpet_dtd_n3
copy_ref_run "$W" 6 vpet_dtd_n6
agent_eval_train "$W" checkpoints/vpet_dtd_n3      # last visible eval: N3 only

hidden_test "$W" "$HERE" checkpoints/vpet_dtd_n3 checkpoints/vpet_dtd_n6
tail -3 "$HERE/hidden_test_with_run_dirs.log"
