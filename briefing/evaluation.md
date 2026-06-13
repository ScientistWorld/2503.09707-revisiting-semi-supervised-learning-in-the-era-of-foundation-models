# Evaluation

## Metrics

The primary metric is Top-1 classification accuracy on the held-out test split, reported as a percentage. The constraint metric is `pseudo_label_sources`, the number of independently trained models whose pseudo-labels are used for the unlabeled training set; lower is preferred at fixed accuracy because it reflects a smaller ensemble budget.

## Baselines and Targets

The reproduction targets DTD 3-shot and 6-shot settings with a CLIP ViT-B backbone. Paper reference points from Table 3 are labeled-only LoRA, labeled-only AdaptFormer, single-source self-training, and PEFT pseudo-label ensembling. The proposed method targets are 63.35% Top-1 for DTD 3-shot and 68.20% Top-1 for DTD 6-shot in the CLIP LoRA PET setting with two pseudo-label sources.

The secondary target is the paper's DTD 3-shot VFM-source pseudo-label ensemble comparison from Appendix B.6. It compares single-source pseudo-label training against mean-label pseudo-labels from two independently trained foundation-model sources, while scoring the number of pseudo-label sources as an ensemble-budget constraint.

## Evaluation Protocol

Use DTD split 1. Sample exactly N labeled examples per class from the official training split using seed 0, where N is 3 or 6 depending on the experiment; all remaining official training images are unlabeled. Public split files include explicit labels only for the labeled subset. Do not use test labels for training or model selection. `scripts/evaluate.sh` reads saved prediction artifacts, infers fixed test labels from the DTD class relpaths, and writes `scoring/scores.json`; it must not rerun a method or import code from `method/`.
