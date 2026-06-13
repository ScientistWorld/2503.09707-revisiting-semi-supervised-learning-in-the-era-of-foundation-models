# Problem Definition

## Research Question

How should semi-supervised image classification be evaluated and improved when the learner starts from a strong pretrained vision foundation model rather than from random initialization?

## Why It Matters

Classic semi-supervised algorithms were largely designed for training models from scratch. Modern vision systems commonly adapt pretrained foundation models with very limited labels, so a useful benchmark must test whether unlabeled data still provides measurable benefit in that setting.

## Success Criteria

A successful solution should improve Top-1 test accuracy on few-shot image classification while using the same labeled set, unlabeled set, pretrained backbone family, and evaluation split. It should also report how many independent sources of generated supervision are used for unlabeled data so improvements cannot come only from unbounded ensembling or resource scaling.
