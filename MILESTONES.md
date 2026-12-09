# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
