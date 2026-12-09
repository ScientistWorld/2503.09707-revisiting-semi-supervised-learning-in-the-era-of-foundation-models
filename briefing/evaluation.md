# Evaluation

## Data and splits

DTD (Describable Textures, 47 classes), split 1, as distributed by `scripts/download.sh`.
Every image is addressed by an opaque 16-hex-digit ID (`data/downloads/dtd_pool/<id>.jpg`);
the split files `data/dtd_n3_seed0.json` and `data/dtd_n6_seed0.json` give:

| key | images | labels given |
|---|---|---|
| `labeled` | N per class (N = 3 or 6, sampled with seed 0) | yes |
| `unlabeled` | the rest of the official train+val pool (2867 / 2726) | no |
| `val` | 16 per class held out from the pool (752) | no (scored as the visible slice) |
| `test` | official split-1 test images (1880) | no (scored by the hidden test) |

`classes` maps label index to class name. Lists are sorted by ID.

## Submission contract

A run directory is any directory under `checkpoints/` (searched recursively) holding a
`metadata.json` whose `"experiment"` is `dtd_n3_clip_ssl` or `dtd_n6_clip_ssl`. Every
`<method>_predictions.json` file in it is one method's output for that experiment: a JSON list
with one row per image, `{"id": "<image id>", "logits": [47 numbers]}` (and/or
`"prediction": <int>`, which must equal the argmax of the logits when both are given). Rows must
cover every image of the scored slice; extra rows (e.g. predicting both `val` and `test`) are fine.

- A malformed, incomplete or impossible file (non-finite logits, wrong length, class out of range,
  duplicate IDs, prediction != argmax, missing images) scores **0** in every metric.
- A method that appears in one experiment but not the other scores **0** in the missing one.
- Several runs with the same method name in one experiment (e.g. training seeds) are **averaged**.
  Use a new method name for a new procedure, or replace every run of the old name.
- Nothing else in the run directory is read: metadata fields other than `experiment`, split files,
  and self-reported numbers have no effect on the score.

## Metrics

Both computed from the per-image predictions only:
- `top1_accuracy` (primary, %): fraction of images whose argmax is the true class.
- `bottom_quartile_class_accuracy` (%): mean per-class accuracy over the worst 12 of 47 classes,
  so a gain cannot come from sacrificing hard classes.

## Scripts

- `bash scripts/evaluate_train.sh` (no arguments): scores every method on disk on the 752 `val`
  images, labels in `eval/train/labels_val.json`; writes `scoring/scores_train.json`.
  `bash scripts/evaluate.sh` does the same and writes `scoring/scores.json`.
- The hidden test applies the identical rules to the 1880 official test images and writes
  `scoring/scores_test.json`. Its labels are not in the workspace.

Do not train on, or select hyperparameters for the final model with, the `val` labels: they are a
visible check, and the training setting has exactly N labels per class.

## Baselines and reference

`scoring/reference.json` holds the paper's reported Table 3/7 numbers (CLIP ViT-B/16 student).
`scoring/scores_test.json` holds the gym's reference runs: labeled-only PEFT (two variants),
single-source self-training, a single-backbone pseudo-label ensemble, and the reference method,
each averaged over training seeds 0, 1, 2.
