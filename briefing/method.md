# Paper's Method

## Key Contribution

VFM-PEFT Ensemble Training (V-PET): a one-round self-training baseline for semi-supervised learning
with vision foundation models (VFMs). Labeled-only parameter-efficient fine-tuning (PEFT) of a VFM is
already competitive with classic SSL; its predictions on unlabeled data are good pseudo-labels, and
different PEFT methods and different VFMs make complementary mistakes, so ensembling them gives
pseudo-labels clean enough to use without any confidence threshold.

## Approach (Algorithm 1)

1. **Supervised PEFT.** For every VFM m and PEFT method n, fine-tune on the labeled set only.
2. **Pseudo-label generation.** Each fine-tuned model predicts every unlabeled image; the argmax is
   turned into a one-hot vector.
3. **Mean-label ensemble.** Average the one-hot vectors over all N x M models, giving a soft label
   per unlabeled image. (Averaging one-hot labels instead of logits or probabilities sidesteps the
   models' incompatible confidence scales.)
4. **Self-training.** Re-initialise one chosen VFM/PEFT pair from the pretrained weights and train
   it once on the labeled set plus all pseudo-labeled images (threshold 0).

Variants: ST (one source, no ensemble), PET (several PEFT methods on one VFM), V-PET (several PEFT
methods x several VFMs).

## Gym reproduction (`method/vpet_clip_peft.py`, `scripts/method.sh`)

- Teachers: {CLIP ViT-B/16, DINOv2 ViT-B/14} x {LoRA (rank 4 on q, v), AdaptFormer (parallel FFN
  adapter, bottleneck 16)}, 50 epochs on the labeled set.
- Student: CLIP ViT-B/16 + LoRA, 30 epochs, each step a batch of 32 labeled + 32 pseudo-labeled
  images, cross-entropy on hard labels + soft cross-entropy on mean labels.
- AdamW, lr 1e-3, weight decay 5e-4, cosine schedule with 2.5% warm-up, weak augmentation (random
  224 crop of a 256 resize + horizontal flip), center crop at test; features L2-normalised before a
  linear head. All settings are one point of the paper's Table 6 grid; the paper's unsupervised
  7-criteria hyperparameter selection is not run.
- Baselines from the same run: labeled-only CLIP LoRA and AdaptFormer, ST (CLIP LoRA source),
  PET (CLIP LoRA + AdaptFormer sources). Three training seeds, scores averaged.

## Main Claims

- Mean-label ensembling over diverse PEFT/VFM teachers beats labeled-only PEFT and single-source
  self-training (ST < PET < V-PET).
- PEFT often beats classic SSL with full fine-tuning in the foundation-model regime.
- Mean labels beat mean logits / probabilities when teacher scales differ; gains grow with more
  diverse sources but with diminishing returns.
- Unsupervised validation criteria reduce hyperparameter-selection leakage.
