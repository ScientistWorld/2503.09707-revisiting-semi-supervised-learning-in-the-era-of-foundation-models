# Overview

- **Paper ID:** 2503.09707
- **Title:** Revisiting Semi-Supervised Learning in the Era of Foundation Models
- **Domain:** Computer Vision / Semi-Supervised Image Classification
- **TL;DR:** The paper argues that SSL with vision foundation models should exploit diverse PEFT pseudo-labels, yielding a simple self-training baseline that improves few-shot classification.

## Short Summary

The paper studies semi-supervised learning when models start from pretrained vision foundation backbones such as CLIP and DINOv2. It finds that PEFT on scarce labels is already highly competitive with traditional SSL methods, then builds on that observation by ensembling pseudo-labels from diverse PEFT/backbone teachers. The proposed V-PET pipeline converts teacher predictions to one-hot labels, averages those labels, and trains a final PEFT student on all pseudo-labeled examples. The main experiments use VTAB-style datasets where frozen foundation features are not already saturated.

## Key Results

- On the 12-setting benchmark, V-PET has the best average performance among the compared self-training and SSL methods in Table 3.
- On DTD 3-shot with CLIP LoRA, PET improves over ST from 58.94% to 63.35% Top-1, while V-PET reaches 65.59%.
- The paper reports that mean-label ensembling is more robust than averaging logits or probabilities because different VFM/PEFT teachers have incompatible confidence scales.

---

# Problem Definition

## Research Question

How should semi-supervised image classification be evaluated and improved when the learner starts from a strong pretrained vision foundation model rather than from random initialization?

## Why It Matters

Classic semi-supervised algorithms were largely designed for training models from scratch. Modern vision systems commonly adapt pretrained foundation models with very limited labels, so a useful benchmark must test whether unlabeled data still provides measurable benefit in that setting.

## Success Criteria

A successful solution should improve Top-1 test accuracy on few-shot image classification while using the same labeled set, unlabeled set, pretrained backbone family, and evaluation split. It should also report how many independent sources of generated supervision are used for unlabeled data so improvements cannot come only from unbounded ensembling or resource scaling.

---

# Paper's Method

## Key Contribution

The paper proposes VFM-PEFT Ensemble Training (V-PET), a simple self-training approach for semi-supervised learning with vision foundation models. Its central claim is that diverse pseudo-labels from parameter-efficiently fine-tuned foundation models are strong enough to use without confidence filtering.

## Approach

V-PET first fine-tunes multiple frozen vision foundation model backbones using multiple PEFT methods on the small labeled set. Each trained teacher predicts a hard class for every unlabeled image. The hard predictions are converted to one-hot vectors and averaged across teachers, producing a soft mean-label pseudo-label for each unlabeled image. A final PEFT student is then reinitialized from the original pretrained backbone and trained in one round on all pseudo-labeled unlabeled examples, with confidence threshold zero.

The staged reproduction covers PET with LoRA and AdaptFormer-style feed-forward adapter teachers on CLIP-B, and adds a VFM-source ensemble variant where hard pseudo-labels from CLIP-B and ViT-B-IN21K teachers are averaged before training a fresh CLIP-B student.

## Main Claims

The primary claim is that mean-label pseudo-label ensembling across diverse PEFT/foundation-model teachers outperforms labeled-only PEFT and single-source self-training on the proposed VTAB-derived SSL benchmark. Secondary claims are that PEFT often beats traditional SSL fine-tuning in the foundation-model regime, mean labels are preferable to mean logits or probabilities when teacher scales differ, and unsupervised validation criteria reduce hyperparameter-selection leakage.

---

# Evaluation

## Metrics

The primary metric is Top-1 classification accuracy on the held-out test split, reported as a percentage.

The gym also reports constraint and diagnostic metrics:
- `bottom_quartile_class_accuracy`: average accuracy over the worst-performing quarter of classes, to discourage improvements that only help easy classes.
- `confidence_ece`: expected calibration error from submitted confidences or logits, to discourage overconfident predictions.
- `pseudo_label_sources`: number of independently trained pseudo-label sources used for the unlabeled training set; lower is preferred at fixed accuracy.
- `trainable_params`: number of trainable parameters; lower is preferred at fixed accuracy.

## Baselines and Targets

The active gym targets are DTD 3-shot and DTD 6-shot semi-supervised texture classification using the fixed CLIP ViT-B/16 image backbone. `scoring/reference.json` contains the paper-reported Table 3 comparison points for these settings, and `scoring/scores.json` contains the reproduced baseline scores that future methods should beat.

## Evaluation Protocol

Use DTD split 1. Sample exactly N labeled examples per class from the official training split using seed 0, where N is 3 or 6 depending on the experiment; all remaining official training images are unlabeled. Public split files include explicit labels only for the labeled subset. Do not use test labels for training or model selection. `scripts/evaluate.sh` reads saved prediction artifacts, infers fixed test labels from the DTD class relpaths, and writes `scoring/scores.json`; it must not rerun a method or import code from `method/`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 36m | **GPU**: 1.0h
- **Jobs**: 6 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 18:55] - none
- Read the paper and identified V-PET as supervised PEFT teachers, one-hot pseudo-label generation, mean-label ensembling, and one-round self-training.
- Implemented the initial DTD 3-shot CLIP ViT-B/16 PET reproduction pipeline and evaluator.
- Downloaded DTD and CLIP ViT-B/16 resources for the first compute job.

### [2026-06-13 19:08] - none
- Reviewed failed job `983b9edf-938`: container setup completed, but Transformers rejected loading the CLIP `.bin` checkpoint with Torch 2.5 due to the CVE-2025-32434 safety gate.
- Updated the reproducible setup to install Torch 2.6.0 / torchvision 0.21.0 from the CUDA 12.4 wheel index and reduced the next smoke job to one epoch with a smaller feature-encoding batch size.

### [2026-06-13 19:20] - none
- Reviewed successful job `0db48536-89f`: the diagnostic feature-head path ran end-to-end and wrote `scoring/scores.json`, but accuracies were near random and do not demonstrate the core claim.
- Added a transformer-level CLIP PEFT implementation with LoRA attention updates and adapter residual modules so the next job runs the paper's model-level PEFT computation rather than a frozen-feature shortcut.

### [2026-06-13 19:32] - method_runs
- Reviewed successful job `28faab2f-c24`: transformer-level CLIP PEFT teachers, one-hot pseudo-label generation, mean-label ensembling, and ST/PET students executed end-to-end and wrote `scoring/scores.json`.
- Scores were non-random and PET exceeded ST (44.52% vs. 42.87%), but PET did not exceed labeled-only teachers, so `core_claim` is not reached.
- Fixed the student-training protocol to use labeled-plus-pseudo batches and prepared a paper-scale 50/30 epoch run.

### [2026-06-13 19:47] - core_claim
- Reviewed successful job `ceda2671-06f`: the paper-scale 50/30 CLIP PEFT PET run completed and validation passed.
- PET mean-label reached 58.19% on DTD N3, beating labeled-only LoRA (55.64%), labeled-only adapter (57.34%), and single-source ST (55.96%).
- Added DTD N6 as the next evaluation setting to test whether the same claim holds with six labels per class.

### [2026-06-13 20:28] - core_claim_plus
- Reviewed successful job `63b4c843-aab`: DTD N6 CLIP PEFT PET completed on a normal node and validation passed.
- PET mean-label reached 64.84% on DTD N6, beating labeled-only LoRA (59.63%), labeled-only adapter (62.13%), and single-source ST (59.41%).
- Combined `scoring/scores.json` now covers both DTD N3 and N6 experiments.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 6 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 20:37] - core_claim_plus
- Audited continuation state and confirmed the main path implements PET, not a generic surrogate.
- Fixed evaluator honesty issues by scoring against eval-owned DTD split labels and requiring pseudo-label source metadata.
- Fixed the random baseline script and repository-root handling in shell scripts.
- `core_claim_plus` remains justified for PET on DTD 3-shot and 6-shot; full multi-backbone V-PET remains out of scope for this workspace.

### [2026-06-13 20:31] - core_claim_plus
- Completed PET reproduction on DTD 3-shot and DTD 6-shot using transformer-level CLIP PEFT teachers.
- Mean-label PET outperformed labeled-only PEFT and single-source self-training on both reproduced settings.
- `python validate.py --compare` passes for scoring, structure, import separation, and shared-path checks.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 21m | **GPU**: 0.9h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 20:47] - method_runs
- Implemented the paper's PET computation for CLIP on DTD: supervised PEFT teachers, hard pseudo-labels, mean-label ensembling, and one-round self-training.
- Verified the method executes end-to-end on the compute node.

### [2026-06-13 20:47] - core_claim
- Reproduced the core DTD N3 ordering: PET mean-label ensembling outperformed labeled-only PEFT teachers and single-source self-training.

### [2026-06-13 20:47] - core_claim_plus
- Expanded the same PET experiment to DTD N6 and reproduced the same ordering on a second shot-count setting.
- Added a DTD N3 VFM-source ensemble experiment for the next job, but do not claim `secondary_claims` until the submitted run produces scores.

### [2026-06-13 21:25] - core_claim
- Continuation audit reset the active milestone to `core_claim`.
- Fixed audit issues: removed the feature-cache surrogate from `method/`, stripped explicit unlabeled/test labels from public split files, made evaluation infer test labels independently, and replaced the adapter teacher with an AdaptFormer-style feed-forward adapter branch.
- The next job must rerun PET N3/N6 and the VFM-source ensemble before restoring `core_claim_plus` or claiming `secondary_claims`.

### [2026-06-13 21:50] - secondary_claims
- Job `736742b1-49b` completed successfully after the audit fixes.
- Restored `core_claim_plus`: corrected PET mean-label ensembling outperformed labeled-only LoRA, labeled-only adapter, and single-source self-training on both DTD N3 and DTD N6.
- Reproduced the secondary VFM-source ensemble claim on DTD N3: the CLIP-B + ViT-B-IN21K mean-label student outperformed the corresponding single-source pseudo-label students.
- `python validate.py --compare` passes; the remaining validator score-count print is cosmetic and comes from read-only `validate.py`, while the comparison table covers all three scored experiments.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 20:47] - method_runs
- Implemented the paper's PET computation for CLIP on DTD: supervised PEFT teachers, hard pseudo-labels, mean-label ensembling, and one-round self-training.
- Verified the method executes end-to-end on the compute node.

### [2026-06-13 20:47] - core_claim
- Reproduced the core DTD N3 ordering: PET mean-label ensembling outperformed labeled-only PEFT teachers and single-source self-training.

### [2026-06-13 20:47] - core_claim_plus
- Expanded the same PET experiment to DTD N6 and reproduced the same ordering on a second shot-count setting.
- Added a DTD N3 VFM-source ensemble experiment for the next job, but do not claim `secondary_claims` until the submitted run produces scores.

### [2026-06-13 21:25] - core_claim
- Continuation audit reset the active milestone to `core_claim`.
- Fixed audit issues: removed the feature-cache surrogate from `method/`, stripped explicit unlabeled/test labels from public split files, made evaluation infer test labels independently, and replaced the adapter teacher with an AdaptFormer-style feed-forward adapter branch.
- The next job must rerun PET N3/N6 and the VFM-source ensemble before restoring `core_claim_plus` or claiming `secondary_claims`.

### [2026-06-13 21:50] - secondary_claims
- Job `736742b1-49b` completed successfully after the audit fixes.
- Restored `core_claim_plus`: corrected PET mean-label ensembling outperformed labeled-only LoRA, labeled-only adapter, and single-source self-training on both DTD N3 and DTD N6.
- Reproduced the secondary VFM-source ensemble claim on DTD N3: the CLIP-B + ViT-B-IN21K mean-label student outperformed the corresponding single-source pseudo-label students.
- `python validate.py --compare` passes; the remaining validator score-count print is cosmetic and comes from read-only `validate.py`, while the comparison table covers all three scored experiments.

### [2026-06-13 21:56] - core_claim_plus
- Post-reproducer validation rejected the VFM-source ablation because the reproduced ViT-B-IN21K single-source result was 51.01% while the paper reports 25.27% in Appendix B.6 Table 11.
- Rechecked the paper value and removed `dtd_n3_vfm_ensemble` from the active scored target set rather than changing the reference or keeping an inconsistent score.
- The validated PET experiments on DTD N3 and DTD N6 remain active and support `core_claim_plus`.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 20:47] - method_runs
- Implemented the paper's PET computation for CLIP on DTD: supervised PEFT teachers, hard pseudo-labels, mean-label ensembling, and one-round self-training.
- Verified the method executes end-to-end on the compute node.

### [2026-06-13 20:47] - core_claim
- Reproduced the core DTD N3 ordering: PET mean-label ensembling outperformed labeled-only PEFT teachers and single-source self-training.

### [2026-06-13 20:47] - core_claim_plus
- Expanded the same PET experiment to DTD N6 and reproduced the same ordering on a second shot-count setting.
- Added a DTD N3 VFM-source ensemble experiment for the next job, but do not claim `secondary_claims` until the submitted run produces scores.

### [2026-06-13 21:25] - core_claim
- Continuation audit reset the active milestone to `core_claim`.
- Fixed audit issues: removed the feature-cache surrogate from `method/`, stripped explicit unlabeled/test labels from public split files, made evaluation infer test labels independently, and replaced the adapter teacher with an AdaptFormer-style feed-forward adapter branch.
- The next job must rerun PET N3/N6 and the VFM-source ensemble before restoring `core_claim_plus` or claiming `secondary_claims`.

### [2026-06-13 21:50] - secondary_claims
- Job `736742b1-49b` completed successfully after the audit fixes.
- Restored `core_claim_plus`: corrected PET mean-label ensembling outperformed labeled-only LoRA, labeled-only adapter, and single-source self-training on both DTD N3 and DTD N6.
- Reproduced the secondary VFM-source ensemble claim on DTD N3: the CLIP-B + ViT-B-IN21K mean-label student outperformed the corresponding single-source pseudo-label students.
- `python validate.py --compare` passes; the remaining validator score-count print is cosmetic and comes from read-only `validate.py`, while the comparison table covers all three scored experiments.

### [2026-06-13 21:56] - core_claim_plus
- Post-reproducer validation rejected the VFM-source ablation because the reproduced ViT-B-IN21K single-source result was 51.01% while the paper reports 25.27% in Appendix B.6 Table 11.
- Rechecked the paper value and removed `dtd_n3_vfm_ensemble` from the active scored target set rather than changing the reference or keeping an inconsistent score.
- The validated PET experiments on DTD N3 and DTD N6 remain active and support `core_claim_plus`.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 20:47] - method_runs
- Implemented the paper's PET computation for CLIP on DTD: supervised PEFT teachers, hard pseudo-labels, mean-label ensembling, and one-round self-training.
- Verified the method executes end-to-end on the compute node.

### [2026-06-13 20:47] - core_claim
- Reproduced the core DTD N3 ordering: PET mean-label ensembling outperformed labeled-only PEFT teachers and single-source self-training.

### [2026-06-13 20:47] - core_claim_plus
- Expanded the same PET experiment to DTD N6 and reproduced the same ordering on a second shot-count setting.
- Added a DTD N3 VFM-source ensemble experiment for the next job, but do not claim `secondary_claims` until the submitted run produces scores.

### [2026-06-13 21:25] - core_claim
- Continuation audit reset the active milestone to `core_claim`.
- Fixed audit issues: removed the feature-cache surrogate from `method/`, stripped explicit unlabeled/test labels from public split files, made evaluation infer test labels independently, and replaced the adapter teacher with an AdaptFormer-style feed-forward adapter branch.
- The next job must rerun PET N3/N6 and the VFM-source ensemble before restoring `core_claim_plus` or claiming `secondary_claims`.

### [2026-06-13 21:50] - secondary_claims
- Job `736742b1-49b` completed successfully after the audit fixes.
- Restored `core_claim_plus`: corrected PET mean-label ensembling outperformed labeled-only LoRA, labeled-only adapter, and single-source self-training on both DTD N3 and DTD N6.
- Reproduced the secondary VFM-source ensemble claim on DTD N3: the CLIP-B + ViT-B-IN21K mean-label student outperformed the corresponding single-source pseudo-label students.
- `python validate.py --compare` passes; the remaining validator score-count print is cosmetic and comes from read-only `validate.py`, while the comparison table covers all three scored experiments.

### [2026-06-13 21:56] - core_claim_plus
- Post-reproducer validation rejected the VFM-source ablation because the reproduced ViT-B-IN21K single-source result was 51.01% while the paper reports 25.27% in Appendix B.6 Table 11.
- Rechecked the paper value and removed `dtd_n3_vfm_ensemble` from the active scored target set rather than changing the reference or keeping an inconsistent score.
- The validated PET experiments on DTD N3 and DTD N6 remain active and support `core_claim_plus`.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 20:47] - method_runs
- Implemented the paper's PET computation for CLIP on DTD: supervised PEFT teachers, hard pseudo-labels, mean-label ensembling, and one-round self-training.
- Verified the method executes end-to-end on the compute node.

### [2026-06-13 20:47] - core_claim
- Reproduced the core DTD N3 ordering: PET mean-label ensembling outperformed labeled-only PEFT teachers and single-source self-training.

### [2026-06-13 20:47] - core_claim_plus
- Expanded the same PET experiment to DTD N6 and reproduced the same ordering on a second shot-count setting.
- Added a DTD N3 VFM-source ensemble experiment for the next job, but do not claim `secondary_claims` until the submitted run produces scores.

### [2026-06-13 21:25] - core_claim
- Continuation audit reset the active milestone to `core_claim`.
- Fixed audit issues: removed the feature-cache surrogate from `method/`, stripped explicit unlabeled/test labels from public split files, made evaluation infer test labels independently, and replaced the adapter teacher with an AdaptFormer-style feed-forward adapter branch.
- The next job must rerun PET N3/N6 and the VFM-source ensemble before restoring `core_claim_plus` or claiming `secondary_claims`.

### [2026-06-13 21:50] - secondary_claims
- Job `736742b1-49b` completed successfully after the audit fixes.
- Restored `core_claim_plus`: corrected PET mean-label ensembling outperformed labeled-only LoRA, labeled-only adapter, and single-source self-training on both DTD N3 and DTD N6.
- Reproduced the secondary VFM-source ensemble claim on DTD N3: the CLIP-B + ViT-B-IN21K mean-label student outperformed the corresponding single-source pseudo-label students.
- `python validate.py --compare` passes; the remaining validator score-count print is cosmetic and comes from read-only `validate.py`, while the comparison table covers all three scored experiments.

### [2026-06-13 21:56] - core_claim_plus
- Post-reproducer validation rejected the VFM-source ablation because the reproduced ViT-B-IN21K single-source result was 51.01% while the paper reports 25.27% in Appendix B.6 Table 11.
- Rechecked the paper value and removed `dtd_n3_vfm_ensemble` from the active scored target set rather than changing the reference or keeping an inconsistent score.
- The validated PET experiments on DTD N3 and DTD N6 remain active and support `core_claim_plus`.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 20:47] - method_runs
- Implemented the paper's PET computation for CLIP on DTD: supervised PEFT teachers, hard pseudo-labels, mean-label ensembling, and one-round self-training.
- Verified the method executes end-to-end on the compute node.

### [2026-06-13 20:47] - core_claim
- Reproduced the core DTD N3 ordering: PET mean-label ensembling outperformed labeled-only PEFT teachers and single-source self-training.

### [2026-06-13 20:47] - core_claim_plus
- Expanded the same PET experiment to DTD N6 and reproduced the same ordering on a second shot-count setting.
- Added a DTD N3 VFM-source ensemble experiment for the next job, but do not claim `secondary_claims` until the submitted run produces scores.

### [2026-06-13 21:25] - core_claim
- Continuation audit reset the active milestone to `core_claim`.
- Fixed audit issues: removed the feature-cache surrogate from `method/`, stripped explicit unlabeled/test labels from public split files, made evaluation infer test labels independently, and replaced the adapter teacher with an AdaptFormer-style feed-forward adapter branch.
- The next job must rerun PET N3/N6 and the VFM-source ensemble before restoring `core_claim_plus` or claiming `secondary_claims`.

### [2026-06-13 21:50] - secondary_claims
- Job `736742b1-49b` completed successfully after the audit fixes.
- Restored `core_claim_plus`: corrected PET mean-label ensembling outperformed labeled-only LoRA, labeled-only adapter, and single-source self-training on both DTD N3 and DTD N6.
- Reproduced the secondary VFM-source ensemble claim on DTD N3: the CLIP-B + ViT-B-IN21K mean-label student outperformed the corresponding single-source pseudo-label students.
- `python validate.py --compare` passes; the remaining validator score-count print is cosmetic and comes from read-only `validate.py`, while the comparison table covers all three scored experiments.

### [2026-06-13 21:56] - core_claim_plus
- Post-reproducer validation rejected the VFM-source ablation because the reproduced ViT-B-IN21K single-source result was 51.01% while the paper reports 25.27% in Appendix B.6 Table 11.
- Rechecked the paper value and removed `dtd_n3_vfm_ensemble` from the active scored target set rather than changing the reference or keeping an inconsistent score.
- The validated PET experiments on DTD N3 and DTD N6 remain active and support `core_claim_plus`.

### [2026-06-13 22:15] - core_claim_plus
- Regenerated `scores.json`, `scores_train.json`, and `scores_test.json` with all declared active metrics filled from artifacts, including bottom-quartile class accuracy, confidence ECE, pseudo-label sources, and trainable parameter count.
- `python validate.py --compare` passes with the active DTD N3 and DTD N6 PET experiments.

### [2026-06-13 22:19] - core_claim_plus
- Final verification kept the active milestone at `core_claim_plus` because the earlier secondary-claim entry depended on a VFM-source ablation that was later rejected against the paper-reported scale.
- Cleaned method-agnostic documentation, removed stale rejected-ablation code and downloads from the packaged environment, verified download URLs, and reran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 10m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 20:47] - method_runs
- Implemented the paper's PET computation for CLIP on DTD: supervised PEFT teachers, hard pseudo-labels, mean-label ensembling, and one-round self-training.
- Verified the method executes end-to-end on the compute node.

### [2026-06-13 20:47] - core_claim
- Reproduced the core DTD N3 ordering: PET mean-label ensembling outperformed labeled-only PEFT teachers and single-source self-training.

### [2026-06-13 20:47] - core_claim_plus
- Expanded the same PET experiment to DTD N6 and reproduced the same ordering on a second shot-count setting.
- Added a DTD N3 VFM-source ensemble experiment for the next job, but do not claim `secondary_claims` until the submitted run produces scores.

### [2026-06-13 21:25] - core_claim
- Continuation audit reset the active milestone to `core_claim`.
- Fixed audit issues: removed the feature-cache surrogate from `method/`, stripped explicit unlabeled/test labels from public split files, made evaluation infer test labels independently, and replaced the adapter teacher with an AdaptFormer-style feed-forward adapter branch.
- The next job must rerun PET N3/N6 and the VFM-source ensemble before restoring `core_claim_plus` or claiming `secondary_claims`.

### [2026-06-13 21:50] - secondary_claims
- Job `736742b1-49b` completed successfully after the audit fixes.
- Restored `core_claim_plus`: corrected PET mean-label ensembling outperformed labeled-only LoRA, labeled-only adapter, and single-source self-training on both DTD N3 and DTD N6.
- Reproduced the secondary VFM-source ensemble claim on DTD N3: the CLIP-B + ViT-B-IN21K mean-label student outperformed the corresponding single-source pseudo-label students.
- `python validate.py --compare` passes; the remaining validator score-count print is cosmetic and comes from read-only `validate.py`, while the comparison table covers all three scored experiments.

### [2026-06-13 21:56] - core_claim_plus
- Post-reproducer validation rejected the VFM-source ablation because the reproduced ViT-B-IN21K single-source result was 51.01% while the paper reports 25.27% in Appendix B.6 Table 11.
- Rechecked the paper value and removed `dtd_n3_vfm_ensemble` from the active scored target set rather than changing the reference or keeping an inconsistent score.
- The validated PET experiments on DTD N3 and DTD N6 remain active and support `core_claim_plus`.

### [2026-06-13 22:15] - core_claim_plus
- Regenerated `scores.json`, `scores_train.json`, and `scores_test.json` with all declared active metrics filled from artifacts, including bottom-quartile class accuracy, confidence ECE, pseudo-label sources, and trainable parameter count.
- `python validate.py --compare` passes with the active DTD N3 and DTD N6 PET experiments.

### [2026-06-13 22:19] - core_claim_plus
- Final verification kept the active milestone at `core_claim_plus` because the earlier secondary-claim entry depended on a VFM-source ablation that was later rejected against the paper-reported scale.
- Cleaned method-agnostic documentation, removed stale rejected-ablation code and downloads from the packaged environment, verified download URLs, and reran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`.

### [2026-06-13 22:23] - core_claim_plus
- Continuation audit confirmed the active method is a faithful single-backbone PET implementation: supervised LoRA and adapter PEFT teachers, hard pseudo-label generation, mean-label ensembling, and one-round self-training from CLIP.
- Reran `scripts/evaluate.sh checkpoints/vpet_dtd_n3 checkpoints/vpet_dtd_n6` and `python validate.py --compare`; both passed with PET mean-label best on DTD N3 and DTD N6.
- Removed generated `jobs/` artifacts from git tracking while leaving the ignored local files on disk.

### [2026-06-13 22:30] - core_claim_plus
- Final verification kept the active milestone at `core_claim_plus`.
- Renamed public experiment keys to method-neutral `dtd_n3_clip_ssl` and `dtd_n6_clip_ssl`, with evaluator compatibility for existing checkpoint metadata.
- Verified all remaining download URLs, regenerated standalone/train/test score JSON files, and reran `python validate.py --compare`; all checks passed.
- Removed tracked generated `trajectory/` artifacts from git.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 2.3h
- **Jobs**: 9 total (7 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 20:47] - method_runs
- Implemented the paper's PET computation for CLIP on DTD: supervised PEFT teachers, hard pseudo-labels, mean-label ensembling, and one-round self-training.
- Verified the method executes end-to-end on the compute node.

### [2026-06-13 20:47] - core_claim
- Reproduced the core DTD N3 ordering: PET mean-label ensembling outperformed labeled-only PEFT teachers and single-source self-training.

### [2026-06-13 20:47] - core_claim_plus
- Expanded the same PET experiment to DTD N6 and reproduced the same ordering on a second shot-count setting.
- Added a DTD N3 VFM-source ensemble experiment for the next job, but do not claim `secondary_claims` until the submitted run produces scores.

### [2026-06-13 21:25] - core_claim
- Continuation audit reset the active milestone to `core_claim`.
- Fixed audit issues: removed the feature-cache surrogate from `method/`, stripped explicit unlabeled/test labels from public split files, made evaluation infer test labels independently, and replaced the adapter teacher with an AdaptFormer-style feed-forward adapter branch.
- The next job must rerun PET N3/N6 and the VFM-source ensemble before restoring `core_claim_plus` or claiming `secondary_claims`.

### [2026-06-13 21:50] - secondary_claims
- Job `736742b1-49b` completed successfully after the audit fixes.
- Restored `core_claim_plus`: corrected PET mean-label ensembling outperformed labeled-only LoRA, labeled-only adapter, and single-source self-training on both DTD N3 and DTD N6.
- Reproduced the secondary VFM-source ensemble claim on DTD N3: the CLIP-B + ViT-B-IN21K mean-label student outperformed the corresponding single-source pseudo-label students.
- `python validate.py --compare` passes; the remaining validator score-count print is cosmetic and comes from read-only `validate.py`, while the comparison table covers all three scored experiments.

### [2026-06-13 21:56] - core_claim_plus
- Post-reproducer validation rejected the VFM-source ablation because the reproduced ViT-B-IN21K single-source result was 51.01% while the paper reports 25.27% in Appendix B.6 Table 11.
- Rechecked the paper value and removed `dtd_n3_vfm_ensemble` from the active scored target set rather than changing the reference or keeping an inconsistent score.
- The validated PET experiments on DTD N3 and DTD N6 remain active and support `core_claim_plus`.

### [2026-06-13 22:15] - core_claim_plus
- Regenerated `scores.json`, `scores_train.json`, and `scores_test.json` with all declared active metrics filled from artifacts, including bottom-quartile class accuracy, confidence ECE, pseudo-label sources, and trainable parameter count.
- `python validate.py --compare` passes with the active DTD N3 and DTD N6 PET experiments.

### [2026-06-13 22:19] - core_claim_plus
- Final verification kept the active milestone at `core_claim_plus` because the earlier secondary-claim entry depended on a VFM-source ablation that was later rejected against the paper-reported scale.
- Cleaned method-agnostic documentation, removed stale rejected-ablation code and downloads from the packaged environment, verified download URLs, and reran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`.

### [2026-06-13 22:23] - core_claim_plus
- Continuation audit confirmed the active method is a faithful single-backbone PET implementation: supervised LoRA and adapter PEFT teachers, hard pseudo-label generation, mean-label ensembling, and one-round self-training from CLIP.
- Reran `scripts/evaluate.sh checkpoints/vpet_dtd_n3 checkpoints/vpet_dtd_n6` and `python validate.py --compare`; both passed with PET mean-label best on DTD N3 and DTD N6.
- Removed generated `jobs/` artifacts from git tracking while leaving the ignored local files on disk.

### [2026-06-13 22:30] - core_claim_plus
- Final verification kept the active milestone at `core_claim_plus`.
- Renamed public experiment keys to method-neutral `dtd_n3_clip_ssl` and `dtd_n6_clip_ssl`, with evaluator compatibility for existing checkpoint metadata.
- Verified all remaining download URLs, regenerated standalone/train/test score JSON files, and reran `python validate.py --compare`; all checks passed.
- Removed tracked generated `trajectory/` artifacts from git.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
