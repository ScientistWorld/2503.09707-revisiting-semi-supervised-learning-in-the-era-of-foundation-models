#!/bin/bash
# Hardening job: reference V-PET (3 training seeds x N3/N6), better / weaker
# variants, the train-on-visible-labels shortcut, then every evaluator and the
# shortcut audit. Resumable: finished students and trained teachers are kept.
set -uo pipefail
cd /home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
mkdir -p logs hardening/runs hardening/logs

date
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "no GPU visible"
python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__, 'gpus', torch.cuda.device_count(), 'bf16', torch.cuda.is_available() and torch.cuda.is_bf16_supported())"
python data/dtd_ssl.py check-pool || exit 1
python data/dtd_ssl.py build-cache || exit 1

# 0) smoke test (1 epoch everything, N3 seed 0, every teacher incl. DINOv2 and CLIP-L)
if [ ! -f hardening/runs/smoke_ok ]; then
  rm -rf tmp/smoke
  SEEDS=0 TE=1 SE=1 OUT=tmp/smoke/checkpoints HR=tmp/smoke/runs CACHE=tmp/smoke/cache PHASES="ref better" \
    bash hardening/gpu_queue.sh 3 cuda:0 > hardening/logs/smoke.log 2>&1
  python eval/test/evaluate_predictions.py --root tmp/smoke/checkpoints --output tmp/smoke/scores_test.json \
    >> hardening/logs/smoke.log 2>&1
  for f in tmp/smoke/checkpoints/vpet_dtd_n3_seed0/vpet_mean_label_predictions.json \
           tmp/smoke/checkpoints/vpet_dtd_n3_seed0/labeled_only_adapter_predictions.json \
           tmp/smoke/runs/better_vpet_clipl/n3_seed0/vpet_clipl_mean_label_predictions.json \
           tmp/smoke/scores_test.json; do
    if [ ! -s "$f" ]; then
      echo "SMOKE FAILED: missing $f"
      tail -80 hardening/logs/smoke.log
      exit 1
    fi
  done
  grep -a "teacher agreement\|top1" hardening/logs/smoke.log | tail -20
  touch hardening/runs/smoke_ok
  echo "smoke OK $(date)"
fi

# 1) GPU queues (job 2: the first job's node died after finishing every reference
#    run; only the better variant's N3 seeds 1-2 and the N6 val-label shortcut remain)
ngpu=$(python -c "import torch; print(torch.cuda.device_count())")
P3=${P3:-"better"}
P6=${P6:-"valcheat"}
if [ "$ngpu" -ge 2 ]; then
  PHASES="$P3" bash hardening/gpu_queue.sh 3 cuda:0 > hardening/logs/queue_n3.log 2>&1 &
  q3=$!
  PHASES="$P6" bash hardening/gpu_queue.sh 6 cuda:1 > hardening/logs/queue_n6.log 2>&1 &
  q6=$!
  wait $q3
  wait $q6
else
  PHASES="$P3" bash hardening/gpu_queue.sh 3 cuda:0 > hardening/logs/queue_n3.log 2>&1
  PHASES="$P6" bash hardening/gpu_queue.sh 6 cuda:0 > hardening/logs/queue_n6.log 2>&1
fi
grep -a "^===\|FAILED\|Traceback\|Error" hardening/logs/queue_n3.log hardening/logs/queue_n6.log | tail -60

# 2) evaluators on the reference runs (checkpoints/ holds only reference runs)
bash scripts/evaluate_train.sh > hardening/logs/evaluate_train.log 2>&1; echo "evaluate_train rc=$?"
bash scripts/evaluate_test.sh > hardening/logs/evaluate_test.log 2>&1; echo "evaluate_test rc=$?"
bash scripts/evaluate.sh > hardening/logs/evaluate.log 2>&1; echo "evaluate rc=$?"

# 3) shortcut / variant audit through the hidden test
python hardening/shortcuts.py > hardening/logs/shortcuts.log 2>&1; echo "shortcuts rc=$?"
cat hardening/summary.txt
date
