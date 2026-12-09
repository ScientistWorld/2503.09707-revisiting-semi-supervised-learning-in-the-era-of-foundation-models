#!/bin/bash
# TEMPORARY (redteam iteration): run every redteam check in one job.
# Restored to the gym's version with git after the job.
set -euo pipefail
cd /home/user
bash redteam/run_all.sh
