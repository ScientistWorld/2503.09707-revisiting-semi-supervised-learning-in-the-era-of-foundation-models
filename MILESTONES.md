# Reproduction Milestones

**Current: secondary_claims**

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

## Stop Justification
- Stopped at `secondary_claims`. The packaged environment now covers the core PET result on two DTD shot-count settings plus one secondary VFM-source pseudo-label diversity ablation; broader VTAB/Table 3 coverage remains future work.
