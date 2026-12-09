#!/bin/bash
# Reproduce the gym's reference end to end in the compute container (no
# internet; run scripts/download.sh beforehand on a node with internet):
# V-PET and the paper's baselines on DTD N=3 and N=6, training seeds 0, 1, 2,
# then the visible (scores.json, scores_train.json) and hidden
# (scores_test.json) evaluations. About 1.5-2 h on 2 A100s.
#
# The hardening study (better/weaker variants, shortcut audit) is in
# hardening/: bash hardening/gpu_queue.sh <shots> <device>, then
# python hardening/shortcuts.py. See HARDENING.md.
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
