# Research Direction

## Research Problem
This benchmark studies semi-supervised image classification when the learner starts from a pretrained vision foundation model and has very few labeled examples plus many unlabeled examples.

## Core Contribution
The paper's contribution is improving pseudo-label use for foundation-model adaptation. Future work should remain focused on how pseudo-labels are generated, combined, selected, calibrated, or consumed during parameter-efficient adaptation.

## Approach Scope
Methods may modify the PEFT modules, pseudo-label aggregation, unsupervised validation, confidence handling, losses, or student-training schedule as long as the method remains a semi-supervised adaptation approach using the fixed benchmark resources.

## Out of Bounds
- Replacing the task with supervised learning on additional labeled data.
- Switching to a larger or unrelated backbone to gain accuracy.
- Using external labeled datasets or test labels.
- Turning the benchmark into a different vision problem such as retrieval, segmentation, or zero-shot text prompting.
