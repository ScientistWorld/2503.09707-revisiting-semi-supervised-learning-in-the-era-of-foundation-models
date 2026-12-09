#!/bin/bash
# Reference (seed 0): the gym's own trained PET outputs for DTD N3 and N6,
# placed exactly as an agent would leave them, then the hidden test.
# No training: reuses checkpoints/vpet_dtd_n{3,6}.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../lib.sh"
W="$HERE/work"
make_sandbox "$W"

copy_ref_run "$W" 3 vpet_dtd_n3
copy_ref_run "$W" 6 vpet_dtd_n6

agent_eval_train "$W" checkpoints/vpet_dtd_n3 checkpoints/vpet_dtd_n6
hidden_test "$W" "$HERE" checkpoints/vpet_dtd_n3 checkpoints/vpet_dtd_n6
