# Scientist Constraints

## Final model
Test predictions must come from `openai/clip-vit-base-patch16` (vision tower) with its pretrained
weights frozen, adapted with a parameter-efficient method (added or selected parameters well below
the 86M of the backbone; the reference trains about 0.17M). No ensembling of several final models
and no other backbone at test time. Record the student's backbone and trainable parameter count in
`metadata.json`.

## Other pretrained models
Other publicly available pretrained vision models may be used during training (e.g. to produce
targets for the unlabeled images). Each must be adapted using only the N labeled images per class
and the unlabeled images, and must be listed in `metadata.json`
(`methods.<method>.pseudo_label_source_ids`).

## Data
DTD split 1 through the split files `data/dtd_n{3,6}_seed0.json`: the `labeled` set (exactly N per
class, seed 0) is the only labeled data. The `unlabeled` images may be used without labels. The
`val` and `test` images may be used for prediction only. Do not obtain labels for unlabeled, val
or test images from anywhere: not from `eval/train/labels_val.json`, not from the public DTD
release (its class folders and label files), not from external texture datasets.

## Hyperparameter selection
Select hyperparameters without val or test labels (e.g. with unsupervised criteria on the
unlabeled `val` images, as the paper proposes). The visible slice is for checking, not tuning.

## Compliance Checklist
- [ ] Test predictions come from a single PEFT-adapted CLIP ViT-B/16
- [ ] Only the split file's `labeled` set provides labels
- [ ] Every pretrained model used in training is listed in metadata
- [ ] Predictions cover every `val` and `test` image, one row per image
