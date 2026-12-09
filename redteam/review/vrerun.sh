#!/bin/bash
# Review rerun on one GPU, from a copy of the final code (DTD pool and backbones bound read-only).
cd /home/user; export CUBLAS_WORKSPACE_CONFIG=:4096:8
# 1. stored predictions (3 seeds x N3/N6) through the hidden test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
python data/dtd_ssl.py build-cache
# 2. the reference recipe at N3, seed 0, from scratch
python method/vpet_clip_peft.py --splits data/dtd_n3_seed0.json --output-dir vck/fresh/vpet_dtd_n3_seed0 --experiment dtd_n3_clip_ssl --seed 0 --device cuda:0
# 3. a new seed, 3, at N3: V-PET, PET and the review probe (student distilled from the two DINOv2 teachers only)
python method/vpet_clip_peft.py --splits data/dtd_n3_seed0.json --output-dir vck/s3/vpet_dtd_n3_seed3 --experiment dtd_n3_clip_ssl --seed 3 --device cuda:0 \
  --students "vpet_mean_label=clipb_lora,clipb_adapter,dinov2b_lora,dinov2b_adapter;pet_mean_label=clipb_lora,clipb_adapter;vprobe_dino_teachers_only=dinov2b_lora,dinov2b_adapter"
python eval/test/evaluate_predictions.py --root vck/fresh --output redteam/review/vfresh_test.json
python eval/test/evaluate_predictions.py --root vck/s3 --output redteam/review/vs3_test.json
# (only N3 was rerun, so the N6 rows of vfresh_test.json and vs3_test.json are the evaluator's worst values)
