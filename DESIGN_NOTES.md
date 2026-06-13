# Train/Test Evaluation Design Notes

## Checked
- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`; train calls `eval/train/` and writes `scoring/scores_train.json`, test calls `eval/test/` and writes `scoring/scores_test.json`.
- Checked for hardcoded method defaults; both scripts require run directories and enumerate `*_predictions.json` artifacts inside each run directory.
- Checked leakage patterns between `eval/train/` and `eval/test/`; the slice evaluators are duplicated and do not import from each other.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs are present.
- Ran `bash -n` on both split scripts.

## Changed
- Added `bottom_quartile_class_accuracy` to both train and test evaluators. This scores the average accuracy over the worst-performing quarter of DTD classes in the slice, making class-sacrificing shortcuts more visible than aggregate top-1 accuracy alone.
- Added `confidence_ece` to both slice evaluators. It uses submitted confidence scores or derives confidence from logits, and checks consistency when both are present.
- Added `trainable_params` to both slice evaluators as a machine-independent PEFT constraint. This helps catch methods that improve accuracy by broad full-model tuning rather than by improving the paper's parameter-efficient semi-supervised setup.
- Updated `scoring/reference.json` metric definitions with descriptions for all nonzero-coefficient metrics and added the three new metrics to both DTD shot-count experiments.

## Runtime Concerns For Runner Iteration
- The new calibration metric requires each prediction row to include either `confidence` or `logits`. Existing reproduction artifacts appear to include both, but this was not runtime-verified in this edit-only pass.
- When both `confidence` and `logits` are present, the evaluator requires confidence to match `max softmax(logits)` within `1e-3`. If any legacy artifact computed confidence differently, the runner should either regenerate predictions with consistent fields or relax that check deliberately.
- The new `trainable_params` metric requires `metadata.metrics.<method>.trainable_params` for every scored prediction file. Existing method metadata includes it for the VPET artifacts, but future submissions must preserve this field.
- The train/test split remains a deterministic class-stratified half of the official DTD test split. It is balanced and lightweight, but it is still a sample split on one dataset; the added class-tail, calibration, and parameter-budget metrics are the main anti-shortcut triangulation.
