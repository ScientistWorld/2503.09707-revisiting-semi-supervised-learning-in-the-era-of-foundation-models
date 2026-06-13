# Reproduction Milestones

**Current: core_claim_plus**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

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

## Stop Justification
- Stopping at `core_claim_plus`: the core PET claim is reproduced on DTD N3 and confirmed on the additional DTD N6 setting. Full V-PET across multiple VFM backbones remains a larger extension.
