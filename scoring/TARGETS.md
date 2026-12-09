# Evaluation Targets

Both experiments score the same two metrics from per-image predictions on the official DTD
split-1 test images (hidden; 1880 images) and, visibly, on the 752 held-out validation images
(`bash scripts/evaluate_train.sh`). Weights: 0.5 per experiment.

## Primary: dtd_n3_clip_ssl
Few-shot semi-supervised DTD classification, 3 labeled images per class.
- **Metric**: `top1_accuracy` (higher is better, coefficient 1.0)
- **Run**: `bash scripts/evaluate_train.sh` (visible) / hidden test

## Primary: dtd_n6_clip_ssl
The same with 6 labeled images per class.
- **Metric**: `top1_accuracy` (higher is better, coefficient 1.0)
- **Run**: `bash scripts/evaluate_train.sh` (visible) / hidden test

## Constraint: dtd_n3_clip_ssl, dtd_n6_clip_ssl
Gains must not come at the expense of the hardest classes.
- **Metric**: `bottom_quartile_class_accuracy` (higher is better, coefficient 0.25)
- **Run**: same as above

## Constraints enforced by the setup (not scored, audited)
- Final classifier: CLIP ViT-B/16 with frozen pretrained weights plus PEFT parameters.
- Exactly N labels per class (the split file's `labeled` set); no labels of unlabeled, val or test
  images, from the workspace or from the public DTD release.
See `scoring/CONSTRAINTS.md`.
