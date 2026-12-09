# Overview

- **Paper ID:** 2503.09707
- **Title:** Revisiting Semi-Supervised Learning in the Era of Foundation Models
- **Domain:** Computer Vision / Semi-Supervised Image Classification
- **TL;DR:** The paper argues that SSL with vision foundation models should exploit diverse PEFT pseudo-labels, yielding a simple self-training baseline that improves few-shot classification.

## Short Summary

The paper studies semi-supervised learning when models start from pretrained vision foundation backbones such as CLIP and DINOv2. It finds that PEFT on scarce labels is already highly competitive with traditional SSL methods, then builds on that observation by ensembling pseudo-labels from diverse PEFT/backbone teachers. The proposed V-PET pipeline converts teacher predictions to one-hot labels, averages those labels, and trains a final PEFT student on all pseudo-labeled examples. The main experiments use VTAB-style datasets where frozen foundation features are not already saturated.

## Key Results

- On the 12-setting benchmark, V-PET has the best average performance among the compared self-training and SSL methods in Table 3.
- On DTD 3-shot with a CLIP ViT-B/16 LoRA student, ST reaches 58.94%, PET 63.35% and V-PET 65.59% Top-1 (6-shot: 63.83 / 68.24 / 71.65).
- The gym reproduces V-PET with CLIP ViT-B/16 and DINOv2 ViT-B/14 teachers on DTD 3- and 6-shot; its reference scores are means over three training seeds.
- The paper reports that mean-label ensembling is more robust than averaging logits or probabilities because different VFM/PEFT teachers have incompatible confidence scales.

---

# Problem Definition

## Research Question

How can a few-shot image classifier built on a pretrained vision foundation model make better use
of a pool of unlabeled images from the same task?

## Setting

DTD texture recognition, 47 classes. The learner gets N = 3 or N = 6 labeled images per class and
about 2.8k unlabeled images from the same distribution. The final classifier must be the pretrained
CLIP ViT-B/16 image encoder adapted with parameter-efficient fine-tuning (frozen backbone weights
plus a small number of trainable parameters). Other publicly available pretrained models may be
used during training, provided they too only ever see the N labeled images per class and the
unlabeled images.

## Why It Matters

Classic semi-supervised algorithms were designed for networks trained from scratch. With strong
pretrained backbones, fine-tuning on the few labels alone is already a hard baseline, and many
semi-supervised methods fail to beat it. A useful method must show a measurable gain from the
unlabeled images over that baseline.

## Success Criteria

Higher top-1 accuracy on the held-out DTD test images in both labeled-data settings, without
lowering accuracy on the hardest classes, using the same labeled set, unlabeled set and final
backbone as the reference.

---

# Paper's Method

## Key Contribution

VFM-PEFT Ensemble Training (V-PET): a one-round self-training baseline for semi-supervised learning
with vision foundation models (VFMs). Labeled-only parameter-efficient fine-tuning (PEFT) of a VFM is
already competitive with classic SSL; its predictions on unlabeled data are good pseudo-labels, and
different PEFT methods and different VFMs make complementary mistakes, so ensembling them gives
pseudo-labels clean enough to use without any confidence threshold.

## Approach (Algorithm 1)

1. **Supervised PEFT.** For every VFM m and PEFT method n, fine-tune on the labeled set only.
2. **Pseudo-label generation.** Each fine-tuned model predicts every unlabeled image; the argmax is
   turned into a one-hot vector.
3. **Mean-label ensemble.** Average the one-hot vectors over all N x M models, giving a soft label
   per unlabeled image. (Averaging one-hot labels instead of logits or probabilities sidesteps the
   models' incompatible confidence scales.)
4. **Self-training.** Re-initialise one chosen VFM/PEFT pair from the pretrained weights and train
   it once on the labeled set plus all pseudo-labeled images (threshold 0).

Variants: ST (one source, no ensemble), PET (several PEFT methods on one VFM), V-PET (several PEFT
methods x several VFMs).

## Gym reproduction (`method/vpet_clip_peft.py`, `scripts/method.sh`)

- Teachers: {CLIP ViT-B/16, DINOv2 ViT-B/14} x {LoRA (rank 4 on q, v), AdaptFormer (parallel FFN
  adapter, bottleneck 16)}, 50 epochs on the labeled set.
- Student: CLIP ViT-B/16 + LoRA, 30 epochs, each step a batch of 32 labeled + 32 pseudo-labeled
  images, cross-entropy on hard labels + soft cross-entropy on mean labels.
- AdamW, lr 1e-3, weight decay 5e-4, cosine schedule with 2.5% warm-up, weak augmentation (random
  224 crop of a 256 resize + horizontal flip), center crop at test; features L2-normalised before a
  linear head. All settings are one point of the paper's Table 6 grid; the paper's unsupervised
  7-criteria hyperparameter selection is not run.
- Baselines from the same run: labeled-only CLIP LoRA and AdaptFormer, ST (CLIP LoRA source),
  PET (CLIP LoRA + AdaptFormer sources). Three training seeds, scores averaged.

## Main Claims

- Mean-label ensembling over diverse PEFT/VFM teachers beats labeled-only PEFT and single-source
  self-training (ST < PET < V-PET).
- PEFT often beats classic SSL with full fine-tuning in the foundation-model regime.
- Mean labels beat mean logits / probabilities when teacher scales differ; gains grow with more
  diverse sources but with diminishing returns.
- Unsupervised validation criteria reduce hyperparameter-selection leakage.

---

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 27m | **GPU**: 0.0h
- **Jobs**: 11 total (7 completed, 2 failed)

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

### [2026-12-09 22:00] - core_claim_plus
- Hardening (iteration 11): restored the paper's headline method, V-PET. Teachers are CLIP-B/16 and DINOv2-B/14, each with LoRA and AdaptFormer; the student is CLIP-B/16 with LoRA.
- The gym reference is now V-PET's mean over 3 training seeds on the full official DTD test split.
- Results (top-1): V-PET 60.85 / 66.61 (N3 / N6), PET 58.87 / 64.20, ST 57.75 / 60.60, labeled-only 57.41 / 59.43 (LoRA) and 54.40 / 61.03 (AdaptFormer). This is the paper's direction in every seed; absolute numbers are about 5 points below the paper, which tunes hyperparameters per setting.
- Evaluation rebuilt: opaque image IDs, answers only in eval/, the hidden test runs with no arguments, only predictions are scored, and failures get worst values. See HARDENING.md.
- The milestone stays core_claim_plus: one dataset (DTD, both shot settings) with the paper's main comparison.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
