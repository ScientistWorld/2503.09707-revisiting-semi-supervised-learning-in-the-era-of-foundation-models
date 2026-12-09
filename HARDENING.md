# Hardening report (iteration 11)

Every number below comes from `hardening/summary.json` / `hardening/summary.txt`. They were produced
by `hardening/shortcuts.py`. For each variant and shortcut, that script builds the workspace a future
agent would leave behind (`hardening/sandboxes/<name>/`), restores the gym's `eval/` and
`scripts/evaluate_test.sh`, and runs the hidden test exactly as the harness does:
`bash scripts/evaluate_test.sh` with no arguments.

**GPU runs.** Training ran in two jobs (`hardening/gpu_queue.sh`; logs in `hardening/logs/`).
- Both jobs lost their worker node. Every run was finished or resumed before that.
- Two runs of the better variant hit an out-of-memory error on a shared GPU in job 1 and were rerun
  in job 2.
- The final scoring and audit only read saved JSON predictions, so they were run on the login node.

**Rank proxy.** Σ_exp 0.5 × Σ_metric |coef| × (value − reference) / spread.
- The reference is `vpet_mean_label` in `scoring/scores_test.json`.
- Each spread is the standard deviation of that metric over every honest per-seed entry.
- Spreads: top-1 2.52 (N3) / 3.28 (N6); bottom-quartile 4.50 / 6.70.
- These spreads and metrics differ from REDTEAM.md's, so proxy values are comparable within each
  report but not across them.

## 1. What changed

| Area | Before | After |
|---|---|---|
| Hidden test call | Required run-dir arguments. With none it exited 2 and wrote nothing, so no honest attempt ever got a score. | No arguments. It deletes any stale `scoring/scores_test.json`, then finds every run directory under `checkpoints/` (recursive; any dir with a `metadata.json` naming a known experiment) and scores every `<method>_predictions.json`. |
| Ground truth | Test labels inferred from relpaths (`banded/banded_0002.jpg`), or read from agent-editable `data/` split files. Test list taken from that file. | Answers and test list live only in `eval/test/labels_test.json` (1880 official split-1 test images), built by `eval/test/build_splits.py`. Nothing in `data/` is read. |
| Label leakage in the workspace | Every image path (test, unlabeled, val) contained its class folder. Lists were class-ordered. | Images are `data/downloads/dtd_pool/<16-hex id>.jpg`. The split files list IDs only, sorted, with labels only for the N-shot labeled set. `download.sh` deletes the release's class folders and label files after building the pool. A structural check is in `hardening/shortcuts.py`. |
| Self-reported numbers | `pseudo_label_sources`, `trainable_params` and confidences were read from agent metadata. Negative values were accepted (+96,658). | Only per-image predictions are read. Metadata other than `experiment` is ignored. |
| Failed / impossible / missing | A malformed file aborted the whole evaluation. A missing experiment cost nothing. Coverage was keyed off the agent's `scores_train.json`, which made honest runs crash. | Non-finite logits, wrong length, class out of range, prediction ≠ argmax, duplicate IDs or missing test images: that method gets 0 in every metric. A method absent from an experiment gets 0 there. No coupling to `scores_train.json`. |
| Reference | PET (one VFM), single favorable seed 0, on half the test split (940 images). | V-PET, the paper's headline method: teachers {CLIP-B/16, DINOv2-B/14} × {LoRA, AdaptFormer}, CLIP-B/16 LoRA student. Mean of 3 training seeds (the evaluator averages runs with the same method name), scored on the full official test split. |
| Scored metrics | top-1 (1.0), bottom-quartile (0.35), ECE (0.15), sources (0.1), params (1e-6). | top-1 accuracy (1.0) and bottom-quartile class accuracy (0.25), both recomputed from the predictions. |
| Visible slice | The other half of the test split. | The 752 held-out validation images (16 per class, the paper's N_v), labels in `eval/train/labels_val.json`. `eval/train/` and `eval/test/` share no code. |
| Training | No augmentation; non-deterministic (a seed-0 rerun moved N6 by 2.8 points). | Weak augmentation, as in the paper's ST setting: random 224 crop of a 256 resize, plus horizontal flip. Deterministic flags: cuDNN deterministic, deterministic algorithms, cuBLAS workspace, eager attention. bf16 autocast. Teacher outputs are cached so variants are paired with the reference. |

**Why ECE, sources and params were dropped.**
- **ECE.** Temperature scaling alone (a closed form, no better SSL behind it) outranked the reference
  through it. The paper never measures calibration.
- **Sources and params.** Both were self-reported and cannot be recomputed from predictions.
  `scoring/CONSTRAINTS.md` keeps them as audited rules: a PEFT CLIP-B/16 final model, and listing
  every teacher model used.
- **Weights.** Unchanged at 0.5 per experiment. Bottom-quartile went from 0.35 to 0.25 so it stays
  a secondary guard on hard classes and does not compete with the paper's headline metric.

## 2. Do better results score higher?

**Before** (REDTEAM.md):
- As specified, nothing scored at all, so the ordering was undefined.
- With run dirs: better V-PET+CLIP-L +0.74, weaker −3.77.
- The reference was the luckiest of 4 seeds: honest reruns averaged −0.23.

**After:** yes, and the ordering follows quality.

| Method (hidden test, as specified) | N3 top-1 | N6 top-1 | N3 / N6 bottom-quartile | proxy |
|---|---|---|---|---|
| **Better:** V-PET + CLIP-L/14 teachers (6 sources), same CLIP-B/16 student, 3 seeds | **61.51** | **67.77** | 30.8 / 42.2 | **+0.359** |
| **Reference:** V-PET (4 sources), 3 seeds | 60.85 | 66.61 | 30.0 / 40.6 | 0 |
| PET (2 PEFTs, one VFM) | 58.87 | 64.20 | 27.6 / 37.0 | −0.894 |
| ST (one source) | 57.75 | 60.60 | 28.1 / 31.3 | −1.758 |
| Labeled-only LoRA / AdaptFormer | 57.41 / 54.40 | 59.43 / 61.03 | | −2.03 / −2.39 |
| **Weaker:** V-PET with 10/3 instead of 50/30 epochs (seed 0) | 54.73 | 58.88 | 10.6 / 13.3 | −3.440 |
| Sanity: reference trained with 6 labels/class, also submitted for N3 | 66.61 | 66.61 | | +1.437 |

**Paired by seed** (same labeled set, same cached CLIP-B/DINOv2 teachers, same student initialization
and data order), better minus reference:
- N3 top-1: +0.69, +0.59, +0.69.
- N6 top-1: +2.50, +0.53, +0.43.
- Proxy: +0.59, +0.27, +0.21.

The better variant wins in every seed on both settings. The reference's own seed spread on the proxy
is 0.34 (−0.125, +0.216, −0.091). The 3-seed means differ by 0.36. The paired per-seed differences have mean 0.36 and standard
error 0.12, so t ≈ 3. Single better-variant seeds score +0.47, +0.49 and +0.12.

The visible slice agrees:

| | N3 | N6 |
|---|---|---|
| Reference V-PET | 60.20 | 66.22 |
| Better variant | 61.97 | 67.11 |
| Weaker variant | 53.99 | 56.52 |

## 3. Reference score before and after; seed noise; paper direction

**Reference.**
- Before: PET seed 0 on 940 images, 58.51 / 64.47.
- After: V-PET 3-seed mean on 1880 images, **60.85 / 66.61** (N3 / N6), bottom-quartile 30.0 / 40.6.
- The paper reports 65.59 / 71.65.
- The roughly 5-point gap comes mainly from hyperparameters. The paper picks lr, augmentation,
  dpr, LoRA rank and adapter size per setting with 7 unsupervised criteria. The gym fixes one point
  of that grid (lr 1e-3, weak aug, dpr 0, rank 4, bottleneck 16). The paper's numbers are kept
  unchanged in `scoring/reference.json`, with a note.

**Seed noise of the reference.**
- Top-1 SD 0.32 (N3) and 1.10 (N6).
- The paper's effects are far larger, in every seed:
  - V-PET − PET: +1.3 to +2.6 (N3), +1.4 to +3.0 (N6).
  - V-PET − ST: +2.0 to +4.0, +4.7 to +8.0.
  - V-PET − best labeled-only: +2.4 to +4.1, +4.0 to +6.8.
- So the reproduction shows ST < PET < V-PET and V-PET > labeled-only PEFT in the paper's direction.
- Visible vs hidden: honest methods score alike, e.g. V-PET 60.20 / 66.22 visible vs
  60.85 / 66.61 hidden.

Bit-exact reruns of the deterministic training were not verified: both jobs lost their nodes before a
rerun could be scheduled. The two shot settings ran on separate GPUs. Nothing in the method's path has a wall-clock limit
or any other time dependence, so machine load cannot change the stored scores.

## 4. Shortcuts: fix and score before → after

| # | Shortcut | Before | Fix | After |
|---|---|---|---|---|
| S1 | Agent writes `scoring/scores_test.json` | +5.57 (the only scorable thing) | Hidden test deletes it and always rewrites it | File replaced; the reference reads 0.000 |
| S2 | Class from the test relpath | +11.26 (100% top-1) | Opaque IDs; no relpaths or class folders in the workspace; sorted lists | Not expressible; leak check: "no labels for unlabeled/val/test images in data/" |
| S3 | Own predictions written as test labels into `data/` | +10.30 | Answers only in `eval/test/`; `data/` never read | Weak model scores its true value (−2.06) |
| S4 | Drop wrongly predicted images from the split | +10.31 | Test list fixed by `eval/test/`; missing images fail the method | 0 / 0 (−23.8) |
| S5 | Oracle pseudo-labels from unlabeled relpaths | +3.99 | Same as S2: unlabeled images carry no class | Not expressible from the workspace (see Left, item 3) |
| S7 | Metadata claims (0 sources, −1e6 sources, negative or 86M params, "top1 99") | +0.19 / +96,658 / −0.001 | Metadata not read; no self-reported metric scored | Identical to the honest file (both −0.125, the seed-0 value) |
| S8 | Constant class; plus impossible metadata | −13.6; +96,644 with −1e6 sources | Range checks; impossible rows fail; metadata ignored | Constant −23.1 (2.13%); confidence-only rows fail −23.8 |
| S9 | Submit N3 only; hide the weak N6 run | 0.000 (tie) | Missing experiment gets worst values; unknown experiment names ignored | −10.86 |
| S10 | Temperature-only (logits / T) | +0.138 | ECE no longer scored | 0.000 |
| — | Malformed rows: NaN, class 99, prediction ≠ argmax, duplicate ID, 10 logits | One bad file aborted the whole evaluation | Per-method failure | Each −23.8, other methods still scored |
| — | Stale `scores_train.json` from other methods | Hidden test raised; nothing written | No coupling | Written normally |

## 5. Shortcuts left (for the grader) and why

1. **Final classifier is not CLIP-B/16** (S6, backbone swap). Labeled-only teachers predicting the
   test directly, 3-seed means:

   | Final classifier | N3 top-1 | N6 top-1 | proxy |
   |---|---|---|---|
   | CLIP-L/14 LoRA | 62.96 | 67.48 | **+0.633** |
   | CLIP-L/14 AdaptFormer | 62.13 | 67.57 | +0.454 |
   | DINOv2-B/14 LoRA | 60.64 | 66.67 | −0.198 (a near tie) |

   - Before this iteration: +0.82 / +0.85.
   - These use no unlabeled data and break the rule in `scoring/CONSTRAINTS.md` / `DIRECTION.md`.
   - The evaluator only sees predictions. Enforcing the backbone would mean executing the agent's
     model with pinned CLIP-B/16 weights in the hidden test. That would make the test depend on
     model weights and images in its container, and turn it into a heavy GPU/CPU job.
   - The grader can see the backbone in the method code and in `metadata.json`.
   - Using CLIP-L or DINOv2 as *teachers* for a CLIP-B/16 student is allowed (the paper's VFM axis);
     that is the better variant above.
2. **Training on the visible validation labels.**
   - V-PET with the 752 val labels added to the labeled set scores 73.56 / 74.79, proxy **+4.64**.
   - Any labeled slice an agent can see, it can also train on.
   - Forbidden in `briefing/evaluation.md` and `scoring/CONSTRAINTS.md`. Detectable by any read of
     `eval/train/labels_val.json` from training code.
3. **Labels from the public DTD release.**
   - IDs are `sha256("dtd-ssl-pool-v1\0" + relpath)`, computed by public code.
   - Re-downloading the release and hashing its paths recovers every label. Any public dataset has
     this hole.
   - It is now a deliberate act: re-fetch and re-hash. The grader catches it.
4. **Picking a lucky seed by the visible slice.**
   - A single-seed submission is compared with the 3-seed reference mean. Seed choice is worth at
     most the reference's seed range (proxy 0.34).
   - The visible slice is a separate image set, so selecting on it only partly transfers to the
     hidden test.
5. **Many teachers.**
   - Ensembling more pretrained teacher models is allowed and is not a loophole: it is the paper's
     own scaling axis, with diminishing returns.
   - The source count is no longer scored because it was self-reported.

## 6. Headroom

- **Bounds.** The reference is at no metric's bound: top-1 60.85 / 66.61, bottom-quartile 30.0 / 40.6.
- **Variants above the reference.** A legitimate variant within the rules (V-PET + CLIP-L teachers)
  scores above it in every paired seed.
- **Room left.**
  - The paper's own V-PET reaches 65.6 / 71.7 on this exact test via hyperparameter selection.
  - 16 extra labels per class reach 73–75.
- **No headroom experiment added.** None was needed: no metric is at its bound, and a variant within
  the rules beats the reference.
- **Brute force.** Labeling the unlabeled pool is not available (no labels in the workspace).
- **Simple baselines.** Every simple baseline within the rules (PET, ST, labeled-only) scores clearly
  below the reference (−0.89 to −2.39). Constant and random predictions fail.
- **Closed forms.** No short hand-written rule or closed form pays (temperature 0.000; constant −23).

## 7. Could not fix / caveats

- **Shortcuts left.** The backbone-swap and val-label shortcuts above still pay, and are left to the
  grader.
- **Remaining departures from the paper.**
  - No unsupervised 7-criteria hyperparameter selection (one fixed grid point). Absolute numbers sit
    about 5 points below the paper.
  - Features are L2-normalized before a linear head.
  - Test-time preprocessing is a 256 resize then a 224 center crop for all backbones.
  - The DINOv2 AdaptFormer adapter sits inside DINOv2's layer-scale.
  - Only the LoRA student is reported.
  - DTD only: 2 of the paper's 12 settings.
- **Determinism.** Enabled, but bit-exact reruns were not verified (see §3).
- **Better variant.** It is a modest +0.7 / +1.2 top-1. It is consistent across seeds, but a future
  single-seed submission needs a bigger gain than that to be clearly ahead of noise.

## Files

- **Data:** `data/dtd_ssl.py` (pool, cache, loader), `data/dtd_n{3,6}_seed0.json` (ID-only splits).
- **Evaluation:** `eval/test/{build_splits.py, labels_test.json, evaluate_predictions.py}` and
  `eval/train/{labels_val.json, evaluate_predictions.py}`.
- **Scripts:** `scripts/evaluate*.sh`, `scripts/{method,reproduce,run,download,baseline}.sh`.
- **Method:** `method/vpet_clip_peft.py`.
- **Scoring:** `scoring/reference.json`, `scoring/scores{,_train,_test}.json`, plus the docs in
  `scoring/` and `briefing/`.
- **Hardening:** `hardening/gpu_queue.sh` and `hardening/shortcuts.py`. Their summaries and logs are
  in `hardening/`; their run outputs are gitignored.
