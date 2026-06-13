# Verification Report

## Initial Assessment
The workspace was mostly usable and already had valid PET results on DTD 3-shot and 6-shot. The claimed historical `secondary_claims` entry was not justified in the final active package: the VFM-source ablation had been rejected because one single-source result was far from the paper-reported scale. The current `MILESTONES.md` header and `action.yaml` correctly used `core_claim_plus`.

## Issues Found
- **Minor:** Method-agnostic documentation still contained a few phrases that exposed the paper's pseudo-label framing outside the metric contract.
- **Minor:** Stale optional VFM-source ablation code and its extra model download remained in the package even though the ablation was excluded from active scoring.
- **Cosmetic:** Generated cache directories and a stale rejected-ablation checkpoint directory were present in ignored artifact locations.

## Fixes Applied
- Generalized `briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, and `scoring/DIRECTION.md` so the strict problem/evaluation files describe the task and metrics without leaking the paper's method.
- Removed the rejected VFM-source ablation script/code path and removed its Hugging Face model fetch from `scripts/download.sh`.
- Removed ignored cache directories and the stale rejected-ablation checkpoint directory.
- Verified all remaining URLs in `scripts/download.sh` with `curl -I -L --max-time 15`.
- Reran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all passed.

## Final Judgment
The workspace is ready for gym use at `core_claim_plus`. It supports improve mode through the reproduced method and checkpoints, and from-scratch mode through method-agnostic problem/evaluation documentation, independent `eval/` code, fixed data splits, and reusable scoring scripts. The milestone should not be raised to `secondary_claims` because the broader VFM-source ablation is intentionally excluded.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: active reproduction covers DTD N3/N6 PET only; broader VFM-source and multi-dataset secondary claims remain unreproduced.

## Continuation Audit
On 2026-06-13 22:23, the method and artifact audits were repeated. `method/vpet_clip_peft.py` still implements the paper's PET steps directly, `scripts/evaluate.sh checkpoints/vpet_dtd_n3 checkpoints/vpet_dtd_n6` regenerated matching scores, and `python validate.py --compare` passed. Generated `jobs/` files were removed from git tracking because they are ignored run artifacts.
