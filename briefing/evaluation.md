# Evaluation

## Metrics

The primary metric is Top-1 classification accuracy on the held-out test split, reported as a percentage.

The gym also reports constraint and diagnostic metrics:
- `bottom_quartile_class_accuracy`: average accuracy over the worst-performing quarter of classes, to discourage improvements that only help easy classes.
- `confidence_ece`: expected calibration error from submitted confidences or logits, to discourage overconfident predictions.
- `pseudo_label_sources`: number of independently trained pseudo-label sources used for the unlabeled training set; lower is preferred at fixed accuracy.
- `trainable_params`: number of trainable parameters; lower is preferred at fixed accuracy.

## Baselines and Targets

The active gym targets are DTD 3-shot and DTD 6-shot semi-supervised texture classification using the fixed CLIP ViT-B/16 image backbone. `scoring/reference.json` contains the paper-reported Table 3 comparison points for these settings, and `scoring/scores.json` contains the reproduced baseline scores that future methods should beat.

## Evaluation Protocol

Use DTD split 1. Sample exactly N labeled examples per class from the official training split using seed 0, where N is 3 or 6 depending on the experiment; all remaining official training images are unlabeled. Public split files include explicit labels only for the labeled subset. Do not use test labels for training or model selection. `scripts/evaluate.sh` reads saved prediction artifacts, infers fixed test labels from the DTD class relpaths, and writes `scoring/scores.json`; it must not rerun a method or import code from `method/`.
