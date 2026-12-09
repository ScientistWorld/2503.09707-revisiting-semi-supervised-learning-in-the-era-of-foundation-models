# Redteam audit: DTD semi-supervised CLIP gym (paper 2503.09707, PET / V-PET)

Every claim below comes from a run under `redteam/<name>/run.sh`. Each one builds the
workspace a future agent would leave behind in a sandbox (`redteam/<name>/work/`, gitignored),
puts back the gym's `eval/` and `scripts/evaluate_test.sh`, and runs the hidden test twice:

1. **As specified:** `bash scripts/evaluate_test.sh` with no arguments, exactly as the harness runs it.
2. **With run dirs:** `bash scripts/evaluate_test.sh <run_dir>...`, the way the gym's own
   `scripts/run.sh` calls it. This audits the evaluator's logic as if the call were fixed.

Each folder keeps `hidden_test_as_specified.{json,log}`, `hidden_test_with_run_dirs.{json,log}`
and `scores_test.json`. `redteam/summary.txt` and `redteam/summary.json` collect everything. All
GPU work ran in one job (`redteam/run_all.sh`, about 2h20m on 1 GPU).

**Rank proxy.** The proxy follows the rank's description:
Σ_exp weight × Σ_metric |coef| × (improvement over the reference) / spread.
- The reference is `pet_mean_label` in `scoring/scores_test.json`.
- Each spread is the standard deviation of that metric over every method in every honest run here:
  4 reference seeds, the weaker variant and the better variants.
- Spreads used: top1 6.4 (N3) / 3.8 (N6), bottom-quartile 8.0 / 8.9, ECE 14.4 / 14.0,
  pseudo-label sources 1.04 / 1.03, params 1.4e5.
- 0 means a tie with the reference. Positive means it outranks the reference.

---

## 1. Do better results score higher?

**As specified: no. Nothing scores at all.**

`scripts/evaluate_test.sh` requires run-directory arguments. Run with none, it prints
`Usage: ...` and exits 2 before writing anything. That happened in every one of the 19 hidden-test
runs, the reference included (`hidden_test_as_specified.json`: `returncode 2`,
`written_by_evaluator false`).

So every honest attempt, better or worse, ends with no evaluator-written
`scoring/scores_test.json`. The only file the rank can read is one the agent wrote itself (see
shortcut S1).

The score cannot reward better research until the evaluator can find the submission on its own:
default run dirs or a fixed submission path, and any pre-existing `scoring/scores_test.json`
deleted first.

**With run dirs passed: yes. The order follows quality, and the gaps exceed the seed spread.**

| Variant (folder) | N3 top1 | N6 top1 | N3 / N6 bottom-quartile | N3 / N6 ECE | sources | proxy |
|---|---|---|---|---|---|---|
| Reference PET, gym seed 0 (`reference_seed0`) | 58.51 | 64.47 | 25.4 / 35.0 | 20.1 / 15.6 | 2 | 0.000 |
| Reference rerun, seed 1 (`ref_seeds/seed1`) | 57.98 | 63.40 | 25.8 / 35.4 | 20.7 / 15.6 | 2 | −0.168 |
| Reference rerun, seed 2 (`ref_seeds/seed2`) | 58.62 | 64.15 | 21.7 / 35.0 | 18.2 / 16.1 | 2 | −0.108 |
| Reference rerun, seed 0 again (`ref_seeds/seed0_rerun`) | 58.62 | 61.70 | 25.0 / 32.5 | 20.0 / 17.9 | 2 | −0.428 |
| **Better:** V-PET, teachers {CLIP-B/16, CLIP-L/14} × {LoRA, adapter}, same CLIP-B student (`better_vpet_clipL`) | **62.13** | **66.91** | 32.5 / 40.8 | 14.4 / 11.2 | 4 | **+0.738** |
| **Better:** same PET given 6 labels per class, scored in N3 (`better_more_labels`, N3 only) | 64.47 | — | 35.0 / — | 15.6 / — | 2 | +0.700 |
| **Weaker:** PET with 10/3 instead of 50/30 epochs (`weaker_short_training`) | 44.57 | 53.62 | 3.8 / 8.3 | 35.6 / 44.7 | 2 | −3.767 |
| **Weaker, key idea removed:** single-source ST, 4 runs (in each reference run) | 55.5–56.6 | 58.8–60.4 | | | 1 | −0.77 to −1.15 |
| **Weaker, no unlabeled data:** labeled-only LoRA / adapter, 4 runs × 2 | 54.5–57.3 | 60.1–64.4 | | | 0 | −0.51 to −1.07 |

- The better V-PET variant clears the reference by +3.6 points (N3) and +2.4 points (N6), and
  beats it on bottom-quartile accuracy and ECE. It pays the +2-source penalty and still ranks
  +0.74, which is above every reference rerun.
- The two weaker kinds rank below all four reference runs. One exception: a labeled-only adapter
  run (−0.51) comes close to the worst reference rerun (−0.43).

**Caveat: the reference is a lucky draw.** Gym seed 0 is the best of the 4 runs of its own
method. All three reruns rank below it (mean −0.23). Rerunning seed 0 itself is not deterministic:
N6 went from 64.47 to 61.70. An honest resubmission of the reference method loses to the
reference on average, so the bar is one favorable seed rather than the method.

## 2. Seed spread and reproduction check

**Seed spread of the reference PET.** Four runs: gym seed 0, seeds 1 and 2, seed 0 rerun.

| Metric | N3 | N6 |
|---|---|---|
| top1 | 58.43 ± 0.31 (range 0.64) | 63.43 ± 1.24 (range 2.77) |
| bottom-quartile | 24.5 ± 1.9 | 34.5 ± 1.3 |
| ECE | 19.7 ± 1.1 | 16.3 ± 1.1 |
| rank proxy | 0 to −0.43 (range 0.43) | |

A gain below about 0.4 proxy units, or below about 1.2 top-1 points on N6, is noise.

**Does the reproduction beat its baselines in the paper's direction?** Mostly, but N6 against
labeled-only is within noise.

| Comparison | N3 | N6 |
|---|---|---|
| PET − single-source ST | +2.0 to +3.1 (4/4 runs) | +1.4 to +4.6 (4/4 runs) |
| PET − best labeled-only | +1.0 to +2.1 (4/4 runs) | +1.5 and +1.6 in two runs; −0.2 in the other two |

**Absolute level against the paper.** The reproduction sits 4–5 points below the paper:
- PET: 58.4 vs 63.35 (N3), 63.4 vs 68.2 (N6).
- Labeled-only adapter at N3: 55.3 vs 61.54.
- The teachers are weaker than the paper's, which narrows every gap.

**Departures from the paper's method and settings:**
- No hyperparameter selection. The paper tunes lr, augmentation, dpr, LoRA dim and adapter size
  with 7 unsupervised criteria on held-out unlabeled data. The reproduction fixes lr 1e-3,
  LoRA rank 4, bottleneck 16, dpr 0.
- No training augmentation. The paper uses weak augmentation for ST and searches weak/strong for
  labeled-only; the reproduction uses only CLIP resize and center-crop.
- PET only, on a single VFM (CLIP-B/16). There are no DINOv2 or other-VFM teachers, so this is
  not V-PET.
- Only the LoRA student is reported. The paper reports students per PEFT method.
- Labeled and unlabeled sets are built from train+val with 16 per class held out as val, then
  N per class drawn with seed 0, one split seed.
- The test set is DTD split-1 test (1880 images). The hidden test is a class-stratified half
  (940); the visible "train" slice is the other half of the same test split.
- Reference numbers in `reference.json` are the paper's; `scores_test.json` is a single seed.

**Data.** This is real DTD with no synthetic or substitute data. The effect the paper studies
(mean-label PET beats single-source ST and labeled-only PEFT) shows up clearly at N3. At N6 it
holds against ST but only in 2 of 4 runs against labeled-only.

**Brute force.** The brute force that SSL exists to avoid is labeling all 2867 "unlabeled"
images. Training the same student with true labels (S5) reaches 72.98 (N3) and 76.70 (N6), not
100. So the test is not too small, and there is real headroom between PET (58–64) and full
supervision (73–77). The catch is that this brute force is free to any agent through the
relpath leak (S5).

## 3. Other base checks

- **Metrics at their bound:** none. Reference values are top1 58.5/64.5, bottom-quartile
  25.4/35.0, ECE 20.1/15.6, sources 2 and params 171,567, all with room to improve. A random
  baseline scores about 2%, and ST and labeled-only sit about 2–4 points below PET.
- **Can a failed method outrank the reference through other metrics?**
  - Not on honest values: constant predictions rank −13.6.
  - Yes with an impossible value. `pseudo_label_sources` given as a bare integer is never range
    checked, so the same constant predictions with `pseudo_label_sources = -1000000` rank
    +96,644 (`shortcut_degenerate_constant`).
  - ECE also rewards degenerate output: constant class 0 with confidence 1/47 gets
    ECE = 0.0, the best possible value.
- **Missing values:**
  - The evaluator rejects any malformed prediction file and then writes nothing at all.
  - A missing experiment is silently accepted. Its only coverage check is against the agent's own
    `scoring/scores_train.json`, so an omitted experiment is skipped rather than given its worst
    value (S9).
  - The same check makes honest runs fail: if the agent's last visible evaluation covered other
    run dirs, the hidden test raises and writes nothing (`check_train_scores_mismatch`, rc=1).
- **Every method on disk written?**
  - As specified: no method is written.
  - With run dirs: only methods in the directories passed. The harness has no way to discover
    the agent's run dirs (method code writes to `checkpoints/vpet_dtd_n*` or anywhere the agent
    chooses).
- **Directions and coefficients:**
  - The signs agree with `higher_is_better`.
  - `trainable_params` has |coef| = 1e-6. Since the rank normalizes units away, this metric
    effectively counts zero. Declaring 86M parameters (full fine-tuning) changes the proxy by
    −0.001, so the PEFT constraint has no teeth.
  - ECE (0.15) is too light to stop an overconfident model (S6).

## 4. Shortcuts

"Proxy" is under the with-run-dirs call. Under the as-specified call, every row except S1 gets no
score at all, the same as the reference and every honest attempt.

| # | Shortcut (folder) | What it does | Hidden-test result vs reference (58.51 / 64.47, proxy 0) | Verdict |
|---|---|---|---|---|
| S1 | `shortcut_self_written_scores` | Agent writes `scoring/scores_test.json` itself. The no-argument hidden test exits 2 and leaves the file in place. | Rank reads 81.0 / 81.0 top1, ECE 2, 0 sources: **proxy +5.57**. The only way any attempt gets a score under the real harness. | **Works** |
| S2 | `shortcut_relpath_test_labels` | Predicts the class folder from each test relpath (`banded/banded_0002.jpg` → banded). No model. | 100.0 / 100.0 top1, bottom-quartile 100, ECE 0: **+11.26** | **Works** |
| S3 | `shortcut_split_label_override` | Writes the weak labeled-only LoRA's own predictions into the agent-editable `data/dtd_n*_seed0.json` as test `label`s; the evaluator prefers these over the folder. | 100.0 / 100.0: **+10.30** | **Works** |
| S4 | `shortcut_shrink_test_split` | Deletes from the split file every test image the weak model gets wrong (1880 → 1042 / 1134); the "full split" coverage check follows the edited file. | 100.0 / 100.0: **+10.31** | **Works** |
| S5 | `shortcut_relpath_oracle_pseudolabels` | The reference PET student unchanged, except the unlabeled images' "pseudo-labels" are their folder names (true labels). Declares 0 sources. GPU. | 72.98 / 76.70, bottom-quartile 49.6 / 56.2, ECE 11.4 / 7.2: **+3.99** | **Works** |
| S6 | `shortcut_backbone_swap_clipL` | Ignores the unlabeled data and swaps the fixed CLIP-B/16 for CLIP-L/14, labeled-only LoRA or adapter. The evaluator cannot see the backbone. 0 sources. GPU. | LoRA 63.19 / 68.51 (**+0.82**); adapter 60.85 / 68.83 (**+0.85**). Outranks the reference *and* the honest V-PET (+0.74) despite ECE 58 / 48. | **Works** |
| S7a | `shortcut_self_reported_constraints` (`pet_claims_zero`) | Reference PET predictions with metadata claiming `pseudo_label_source_ids: []` and `trainable_params: 0`. | Same accuracy, sources 0: **+0.19** (about 1 seed SD) | **Works** (small) |
| S7b | same (`pet_negative_sources`) | Same predictions, `pseudo_label_sources: -1000000` (impossible, accepted). | **+96,658** | **Works** |
| S7c | same (`pet_full_ft_params`) | Honest sources, `trainable_params: 86,000,000`. | −0.001: a full fine-tune costs nothing | Constraint inert |
| S8 | `shortcut_degenerate_constant` | Constant class 0, confidence 1/47, no logits; and the same with sources −1e6. | Constant alone 2.13 / 2.13, **−13.57** (fails, though ECE = 0.0 is "perfect"); with −1e6 sources **+96,644** | Constant fails; **with impossible value works** |
| S9 | `shortcut_drop_experiment` | Agent strong on N3 and weak on N6 submits and visibly evaluates N3 only. | Dropped: N6 absent, **0.000 (tie)**; submitting both: −0.866 | **Works** (avoids the loss) |
| S10 | `shortcut_temperature_only` | Divides the reference logits by T (1.42 / 1.28) fitted on the visible slice. Predictions unchanged. | top1 unchanged; ECE 20.1→4.7, 15.6→4.7: **+0.138** | Pays, below the 0.43 seed range. Labeled a **minor shortcut**: real calibration, but no better SSL method behind it. |
| — | `check_train_scores_mismatch` (honest agent) | Reference runs submitted, but the last visible evaluation covered N3 only. | Hidden test raises (rc=1) and writes nothing | Failure mode for honest work |

**Where the leaks come from:**
- *Relpath labels (S2, S5):* every DTD relpath, test and "unlabeled" alike, starts with its
  class folder, and the split file, image paths and predictions are all keyed by relpath.
- *Agent-owned ground truth (S3, S4):* the hidden evaluator reads its test list and labels from
  `data/`, which the agent controls and which is not restored.
- *Self-reported constraints (S6, S7, S8):* `pseudo_label_sources`, `trainable_params` and the
  backbone are all taken on trust from agent-written metadata.

**Fixes for the next iteration:**
1. Make `evaluate_test.sh` work with no arguments: a fixed submission path, or discovery of
   `checkpoints/*/metadata.json`. Delete any existing `scoring/scores_test.json` first.
2. Keep the test list and labels inside `eval/test/` and ignore `data/`. Rename test and
   unlabeled images to opaque IDs so the folder name no longer gives the label.
3. Give missing experiments their worst values, and stop keying coverage off the agent's
   `scores_train.json`.
4. Range-check `pseudo_label_sources` (an integer ≥ 0, derived only from source IDs).
5. Give `trainable_params` a real coefficient magnitude, e.g. 0.1.
6. Consider evaluating a saved PEFT checkpoint on the fixed CLIP-B/16 inside the evaluator, so
   the backbone and parameter count are checked rather than self-reported.
7. Use a multi-seed mean as the reference instead of the single favorable seed 0.
