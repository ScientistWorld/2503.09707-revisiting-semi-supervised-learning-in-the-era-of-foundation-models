# Train/Test Evaluation Design Notes

Current design (iteration 11). HARDENING.md has the full rationale and the audit numbers.

- **Slices.** The visible slice (`eval/train/`) is the 752 held-out validation images (16 per class,
  the paper's N_v). The hidden test (`eval/test/`) is the 1880 official DTD split-1 test images.
  Answers live in `eval/train/labels_val.json` and `eval/test/labels_test.json`. Both are built by
  `eval/test/build_splits.py` from the public release.
- **No label leakage.** Images are addressed by opaque IDs. The public split files carry labels only
  for the N-shot labeled set.
- **Same rules on both sides.** The two evaluators are independent copies with identical rules:
  - They discover every run directory under `checkpoints/` with no arguments.
  - They score every `<method>_predictions.json` from per-image logits or predictions only.
  - A malformed, incomplete or missing submission gets 0.
  - Runs with the same method name are averaged.
- **Scored metrics.** `top1_accuracy` (1.0) and `bottom_quartile_class_accuracy` (0.25).
  - Calibration (ECE) was dropped because temperature scaling alone gamed it.
  - Pseudo-label source counts and trainable-parameter counts were dropped because they were
    self-reported. They remain audited rules in `scoring/CONSTRAINTS.md`.
