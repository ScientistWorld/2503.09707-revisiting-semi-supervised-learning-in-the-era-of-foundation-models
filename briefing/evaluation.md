# Evaluation

## Metrics

The primary metric is Top-1 classification accuracy on the held-out test split, reported as a percentage. The constraint metric is `pseudo_label_sources`, the number of independently trained models whose pseudo-labels are used for the unlabeled training set; lower is preferred at fixed accuracy because it reflects a smaller ensemble budget.

## Baselines and Targets

The initial reproduction targets DTD 3-shot with a CLIP ViT-B backbone. Paper reference points from Table 3 are labeled-only LoRA, labeled-only AdaptFormer, single-source self-training, and PEFT pseudo-label ensembling. The proposed method target is 63.35% Top-1 for the CLIP LoRA PET setting with two pseudo-label sources.

## Evaluation Protocol

Use DTD split 1. Sample exactly three labeled examples per class from the official training split using seed 0; all remaining official training images are unlabeled. Do not use test labels for training or model selection. `scripts/evaluate.sh` reads saved prediction artifacts and writes `scoring/scores.json`; it must not rerun a method or import code from `method/`.
