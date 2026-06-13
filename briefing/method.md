# Paper's Method

## Key Contribution

The paper proposes VFM-PEFT Ensemble Training (V-PET), a simple self-training approach for semi-supervised learning with vision foundation models. Its central claim is that diverse pseudo-labels from parameter-efficiently fine-tuned foundation models are strong enough to use without confidence filtering.

## Approach

V-PET first fine-tunes multiple frozen vision foundation model backbones using multiple PEFT methods on the small labeled set. Each trained teacher predicts a hard class for every unlabeled image. The hard predictions are converted to one-hot vectors and averaged across teachers, producing a soft mean-label pseudo-label for each unlabeled image. A final PEFT student is then reinitialized from the original pretrained backbone and trained in one round on all pseudo-labeled unlabeled examples, with confidence threshold zero.

The staged reproduction covers PET with LoRA and AdaptFormer-style feed-forward adapter teachers on CLIP-B, and adds a VFM-source ensemble variant where hard pseudo-labels from CLIP-B and ViT-B-IN21K teachers are averaged before training a fresh CLIP-B student.

## Main Claims

The primary claim is that mean-label pseudo-label ensembling across diverse PEFT/foundation-model teachers outperforms labeled-only PEFT and single-source self-training on the proposed VTAB-derived SSL benchmark. Secondary claims are that PEFT often beats traditional SSL fine-tuning in the foundation-model regime, mean labels are preferable to mean logits or probabilities when teacher scales differ, and unsupervised validation criteria reduce hyperparameter-selection leakage.
