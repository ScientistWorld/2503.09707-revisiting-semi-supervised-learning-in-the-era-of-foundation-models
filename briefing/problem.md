# Problem Definition

## Research Question

How can a few-shot image classifier built on a pretrained vision foundation model make better use
of a pool of unlabeled images from the same task?

## Setting

DTD texture recognition, 47 classes. The learner gets N = 3 or N = 6 labeled images per class and
about 2.8k unlabeled images from the same distribution. The final classifier must be the pretrained
CLIP ViT-B/16 image encoder adapted with parameter-efficient fine-tuning (frozen backbone weights
plus a small number of trainable parameters). Other publicly available pretrained models may be
used during training, provided they too only ever see the N labeled images per class and the
unlabeled images.

## Why It Matters

Classic semi-supervised algorithms were designed for networks trained from scratch. With strong
pretrained backbones, fine-tuning on the few labels alone is already a hard baseline, and many
semi-supervised methods fail to beat it. A useful method must show a measurable gain from the
unlabeled images over that baseline.

## Success Criteria

Higher top-1 accuracy on the held-out DTD test images in both labeled-data settings, without
lowering accuracy on the hardest classes, using the same labeled set, unlabeled set and final
backbone as the reference.
