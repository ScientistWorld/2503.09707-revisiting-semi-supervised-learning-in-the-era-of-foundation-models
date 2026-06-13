# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-13 20:31] - core_claim_plus
- Completed PET reproduction on DTD 3-shot and DTD 6-shot using transformer-level CLIP PEFT teachers.
- Mean-label PET outperformed labeled-only PEFT and single-source self-training on both reproduced settings.
- `python validate.py --compare` passes for scoring, structure, import separation, and shared-path checks.

## Stop Justification
- Completed at milestone `core_claim_plus`.
