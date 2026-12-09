# Verification Report

## Initial Assessment
The workspace started at `core_claim_plus`, with valid DTD 3-shot and 6-shot PET results already present. The milestone is justified: the active method implements the paper's single-backbone PET computation and the reproduced scores show the proposed method outperforming labeled-only and single-source self-training baselines on both active settings. The workspace should not be raised to `secondary_claims` because the broader VFM-source ablation was previously rejected against the paper-reported scale and is not part of active scoring.

## Issues Found
- **Minor:** Active experiment identifiers used the paper-method acronym in public scoring keys and method-agnostic documentation, which made from-scratch mode less clean.
- **Minor:** Generated trajectory transcript files were still tracked in git even though they are ignored run artifacts.
- **Cosmetic:** `README.md` and `manifest.json` have pre-existing system-managed root modifications; they are not part of the research gym source and were left untouched.

## Fixes Applied
- Renamed the public active experiment keys to `dtd_n3_clip_ssl` and `dtd_n6_clip_ssl` across scoring JSON, target docs, constraints, scripts, and method defaults.
- Updated the standalone, train, and test evaluators to accept legacy checkpoint metadata with the old experiment keys while emitting the method-agnostic public keys.
- Removed tracked `trajectory/` generated artifacts from the git index.
- Verified every URL in `scripts/download.sh` with `curl -I -L --max-time 15`; DTD and all CLIP files resolve to HTTP 200.
- Reran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`; all passed.

## Final Judgment
The workspace is ready for gym use. Improve-mode agents can run against the reproduced PET artifacts and method code; from-scratch agents can use the method-agnostic problem statement, fixed DTD splits, independent evaluator, and scoring docs without needing the paper's implementation details. The active scoring includes benefit metrics and constraints, and the train/test slice checks are wired through the same artifact interface.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: active reproduction covers DTD N3/N6 single-backbone PET only; broader VFM-source and multi-dataset secondary claims remain unreproduced.

## Update (iteration 11)
Superseded in parts by HARDENING.md. The scored experiments, metrics, reference method (now V-PET) and evaluation protocol changed; see HARDENING.md for current verification.
