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

## Stop Justification
- Not stopped. Next action submits the VFM-source ensemble job.
