#!/bin/bash
# Score the existing final VPET prediction artifacts on the visible train
# slice and held-out test slice. This job is post-hoc JSON evaluation only.

set -euo pipefail

cd /home/user

bash scripts/evaluate_train.sh checkpoints/vpet_dtd_n3 checkpoints/vpet_dtd_n6
bash scripts/evaluate_test.sh checkpoints/vpet_dtd_n3 checkpoints/vpet_dtd_n6
