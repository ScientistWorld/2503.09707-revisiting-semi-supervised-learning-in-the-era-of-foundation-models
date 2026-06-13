# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-13 20:37] - core_claim_plus
- Audited continuation state and confirmed the main path implements PET, not a generic surrogate.
- Fixed evaluator honesty issues by scoring against eval-owned DTD split labels and requiring pseudo-label source metadata.
- Fixed the random baseline script and repository-root handling in shell scripts.
- `core_claim_plus` remains justified for PET on DTD 3-shot and 6-shot; full multi-backbone V-PET remains out of scope for this workspace.

### [2026-06-13 20:31] - core_claim_plus
- Completed PET reproduction on DTD 3-shot and DTD 6-shot using transformer-level CLIP PEFT teachers.
- Mean-label PET outperformed labeled-only PEFT and single-source self-training on both reproduced settings.
- `python validate.py --compare` passes for scoring, structure, import separation, and shared-path checks.

## Stop Justification
- Completed at milestone `core_claim_plus`.
