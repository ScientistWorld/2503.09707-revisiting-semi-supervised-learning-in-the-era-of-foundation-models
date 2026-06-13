# Evaluation Targets

## Primary: dtd_n3_clip_pet
Tests few-shot semi-supervised classification on DTD using the fixed labeled/unlabeled/test split.
- **Metric**: `top1_accuracy` (higher is better)
- **Run**: `bash scripts/evaluate.sh <run_dir>`

## Primary: dtd_n6_clip_pet
Tests whether the same semi-supervised improvement holds on DTD with six labeled examples per class.
- **Metric**: `top1_accuracy` (higher is better)
- **Run**: `bash scripts/evaluate.sh <run_dir>`

## Secondary: dtd_n3_vfm_ensemble
Tests whether combining pseudo-labels from two different VFM backbones improves DTD 3-shot self-training over either source alone.
- **Metric**: `top1_accuracy` (higher is better)
- **Run**: `bash scripts/evaluate.sh <run_dir>`

## Constraint: dtd_n3_clip_pet
Tracks the number of teacher pseudo-label sources used to train on the unlabeled set.
- **Metric**: `pseudo_label_sources` (lower is better at fixed accuracy)
- **Run**: `bash scripts/evaluate.sh <run_dir>`

## Constraint: dtd_n6_clip_pet
Tracks the number of teacher pseudo-label sources used to train on the unlabeled set for the six-shot setting.
- **Metric**: `pseudo_label_sources` (lower is better at fixed accuracy)
- **Run**: `bash scripts/evaluate.sh <run_dir>`

## Constraint: dtd_n3_vfm_ensemble
Tracks whether the student used one pseudo-label source or a two-source VFM ensemble.
- **Metric**: `pseudo_label_sources` (lower is better at fixed accuracy)
- **Run**: `bash scripts/evaluate.sh <run_dir>`
