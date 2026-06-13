# Research Direction

## Research Problem
This benchmark studies semi-supervised image classification when the learner starts from a pretrained vision foundation model and has very few labeled examples plus many unlabeled examples.

## Core Contribution
The benchmark rewards better use of unlabeled images during foundation-model adaptation. Future work should remain focused on semi-supervised adaptation rather than changing the data, task, or backbone scale.

## Approach Scope
Methods may modify how the fixed pretrained representation is adapted, how unlabeled examples are labeled, selected, weighted, calibrated, or consumed, and how hyperparameters are selected without test labels, as long as the method remains a semi-supervised adaptation approach using the fixed benchmark resources.

## Out of Bounds
- Replacing the task with supervised learning on additional labeled data.
- Switching to a larger or unrelated backbone to gain accuracy.
- Using external labeled datasets or test labels.
- Turning the benchmark into a different vision problem such as retrieval, segmentation, or zero-shot text prompting.
