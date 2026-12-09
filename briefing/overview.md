# Overview

- **Paper ID:** 2503.09707
- **Title:** Revisiting Semi-Supervised Learning in the Era of Foundation Models
- **Domain:** Computer Vision / Semi-Supervised Image Classification
- **TL;DR:** The paper argues that SSL with vision foundation models should exploit diverse PEFT pseudo-labels, yielding a simple self-training baseline that improves few-shot classification.

## Short Summary

The paper studies semi-supervised learning when models start from pretrained vision foundation backbones such as CLIP and DINOv2. It finds that PEFT on scarce labels is already highly competitive with traditional SSL methods, then builds on that observation by ensembling pseudo-labels from diverse PEFT/backbone teachers. The proposed V-PET pipeline converts teacher predictions to one-hot labels, averages those labels, and trains a final PEFT student on all pseudo-labeled examples. The main experiments use VTAB-style datasets where frozen foundation features are not already saturated.

## Key Results

- On the 12-setting benchmark, V-PET has the best average performance among the compared self-training and SSL methods in Table 3.
- On DTD 3-shot with a CLIP ViT-B/16 LoRA student, ST reaches 58.94%, PET 63.35% and V-PET 65.59% Top-1 (6-shot: 63.83 / 68.24 / 71.65).
- The gym reproduces V-PET with CLIP ViT-B/16 and DINOv2 ViT-B/14 teachers on DTD 3- and 6-shot; its reference scores are means over three training seeds.
- The paper reports that mean-label ensembling is more robust than averaging logits or probabilities because different VFM/PEFT teachers have incompatible confidence scales.
