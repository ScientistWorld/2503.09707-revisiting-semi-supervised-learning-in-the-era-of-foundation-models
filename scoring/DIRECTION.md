# Research Direction

## Research Problem
Semi-supervised image classification when the learner starts from pretrained vision foundation
models, has very few labeled examples per class and a larger pool of unlabeled examples.

## Core Contribution
The benchmark rewards better use of the unlabeled images while adapting a fixed CLIP ViT-B/16
classifier: higher test accuracy in both label regimes, without losing the hardest classes.

## Approach Scope
Anything that changes how the unlabeled pool is exploited: how targets for unlabeled images are
produced, combined, weighted, filtered or refined; how the final PEFT classifier is trained on
labeled and unlabeled images; which PEFT method the final classifier uses; how hyperparameters are
chosen without labels; which publicly available pretrained models help during training.

## Out of Bounds
- Using any labels beyond the N per class of the split file (including the visible val labels and
  the public DTD release's labels).
- A different or larger backbone, or an ensemble of models, as the final test-time classifier.
- External labeled texture data.
- Turning the task into zero-shot text prompting, retrieval or another problem.
