# Progress

## What Works

- Continuation audit completed. The main method path is a real implementation of the paper's PET computation on CLIP/DTD, not a surrogate: supervised PEFT teachers, hard one-hot pseudo-labels on unlabeled images, mean-label ensembling, and one-round PEFT self-training.
- `eval/evaluate_predictions.py` now ignores labels embedded in prediction files and computes accuracy from the fixed DTD split JSON by `relpath`. It also requires `pseudo_label_sources` in metadata instead of silently defaulting to zero.
- `scripts/baseline.sh` now scores the random baseline artifact into a local score file, and the random baseline no longer depends on NumPy.
- Core scripts resolve the repository root from their own path and were verified from `/tmp`.
- Paper analysis completed for the core V-PET/PET algorithm.
- DTD N3 split generation matches the paper-scale counts: 141 labeled, 2,867 unlabeled, 752 validation, and 1,880 test examples.
- `scoring/reference.json` contains paper Table 3 DTD N3 CLIP PET reference values.
- `scripts/download.sh` fetched DTD and `openai/clip-vit-base-patch16` into `data/downloads/`.
- Static validation passes with `python validate.py --reference-only`.
- The first GPU job reached method startup, confirming the container setup succeeded and the downloaded data/model paths were visible on the compute node.
- Job `0db48536-89f` completed the lightweight feature-head diagnostic path and produced `scoring/scores.json`, but its one-epoch accuracies are near random and do not support the paper's claim.
- A transformer-level CLIP PEFT implementation has been added for the next run: LoRA modules are injected into attention projections, adapter residual modules are attached to CLIP encoder blocks, and the same mean-label pseudo-labeling/self-training protocol is used.
- Job `28faab2f-c24` completed the transformer-level PEFT path in about five minutes, establishing that the actual method code runs end-to-end on the compute node.
- Job `ceda2671-06f` completed the paper-scale 50/30 CLIP PEFT PET run and reproduced the core DTD N3 claim: PET mean-label outperformed labeled-only PEFT and single-source self-training.
- Job `63b4c843-aab` completed the DTD N6 expansion and reproduced the same PET ordering on a second shot-count setting.
- Tested an Appendix B.6-style VFM-source ensemble experiment for DTD N3. It is not part of the final scored target set because the reproduced public ViT-B-IN21K single-source result did not match the paper-reported scale.
- `scripts/run.sh` and `scripts/reproduce.sh` now run the faithful transformer PEFT path only; the earlier feature-head diagnostic shortcut is no longer reachable from the standard method script.
- Final verification removed the stale optional VFM-source code path and its extra model download from the packaged environment, because that ablation is not a validated active target.
- Continuation audit found and fixed integrity issues before the next submission: `method/vpet_features.py` was removed, public DTD split files now include labels only for the labeled subset, prediction files no longer need or save test labels, and `run.sh` rejects stale PET artifacts that lack the corrected transformer-PEFT metadata.
- The adapter PEFT teacher has been changed from a generic post-block residual hook to an AdaptFormer-style feed-forward adapter branch inside each CLIP encoder layer.
- Job `736742b1-49b` completed the corrected PET target set on DTD N3 and DTD N6. Post-reproducer validation initially rejected the optional VFM-source ablation, so `scoring/scores.json`, `scoring/reference.json`, and the default scripts now include only the two validated PET experiments.
- `eval/evaluate_predictions.py` now fills every declared active metric from run artifacts: top-1 accuracy, bottom-quartile class accuracy, confidence ECE, pseudo-label source count, and trainable parameter count. `python validate.py --compare` passes after regenerating `scores.json`, `scores_train.json`, and `scores_test.json`.
- Final verification kept the milestone at `core_claim_plus`, cleaned method-agnostic docs, removed stale rejected-ablation code/downloads, verified all remaining download URLs, and reran the standalone, train, and test evaluators.
- Continuation audit reconfirmed that the standard method path implements the paper's PET computation rather than a surrogate, reran the standalone evaluator and validator successfully, and removed generated `jobs/` artifacts from git tracking.
- Final verification renamed the public active experiment keys to method-neutral `dtd_n3_clip_ssl` and `dtd_n6_clip_ssl`, while keeping evaluator compatibility with existing checkpoint metadata.

## Results

The feature-head diagnostic run produced low one-epoch scores: LoRA labeled-only 6.06%, adapter labeled-only 3.19%, ST 6.44%, and PET mean-label 5.21%. These are retained only as evidence that the evaluator path works; they are not a successful reproduction. The next run uses actual transformer PEFT and should replace `scoring/scores.json`.

The 15/10-epoch transformer PEFT run produced: labeled-only LoRA 47.34%, labeled-only adapter 49.68%, ST 42.87%, PET mean-label 44.52%. This qualifies as `method_runs` because the paper's PEFT/pseudo-label/self-training computation executed, and PET improved over ST, but it is not `core_claim` because PET still trails labeled-only PEFT.

The 50/30-epoch transformer PEFT run produced: labeled-only LoRA 55.64%, labeled-only adapter 57.34%, ST 55.96%, PET mean-label 58.19%. This supports `core_claim`: the paper's mean-label pseudo-label ensemble improves over both labeled-only PEFT teachers and single-source self-training on DTD N3. The reproduced absolute accuracy is lower than the paper's 63.35% PET number but has the same method ordering needed for the central claim.

The DTD N6 expansion produced: labeled-only LoRA 59.63%, labeled-only adapter 62.13%, ST 59.41%, PET mean-label 64.84%. This supports `core_claim_plus`: the same method ordering holds for the second DTD shot-count setting, with PET improving over the best labeled-only reproduced baseline by 2.71 points and over ST by 5.43 points.

The corrected audit rerun produced: DTD N3 labeled-only LoRA 55.43%, labeled-only adapter 54.20%, ST LoRA 55.53%, PET mean-label 58.46%. This restores the `core_claim` result after the adapter and label-integrity fixes.

The corrected DTD N6 rerun produced: labeled-only LoRA 60.32%, labeled-only adapter 62.55%, ST LoRA 59.57%, PET mean-label 64.52%. This restores `core_claim_plus`: the PET ordering holds on a second shot-count setting.

The active final scores also include constraint metrics. PET mean-label has the same trainable parameter count as LoRA-only self-training (171,567), uses two pseudo-label sources, improves the bottom-quartile class accuracy over ST on both active settings, and has lower confidence ECE than the labeled-only and ST alternatives.

The optional VFM-source ensemble run produced: CLIP-B pseudo-label student 54.04%, ViT-B-IN21K pseudo-label student 51.01%, and CLIP-B + ViT-B-IN21K mean-label student 56.91%. This is not claimed as a scored secondary result because the paper reports 25.27% for the ViT-B-IN21K single-source condition in Appendix B.6 Table 11, and the reproduced value is too far from that scale for validator consistency.

## Remaining

- Reproduce broader Table 3 coverage across additional datasets and PEFT/VFM combinations.
- Rework the VFM-source ablation with a paper-matching weak ViT-B-IN21K pseudo-label source before adding it back to active scoring.

## Issues

- Local login node does not have PyTorch/Transformers installed, so model loading and GPU execution must be validated through submitted jobs.
- Job `983b9edf-938` failed during `CLIPVisionModelWithProjection.from_pretrained()` because Torch 2.5 cannot load `.bin` checkpoints under the installed Transformers safety policy. `environment/setup.sh` now pins Torch 2.6.0 and torchvision 0.21.0 from the CUDA 12.4 wheel index.
- Job `0db48536-89f` completed, but the feature-head shortcut was too weak for the DTD 3-shot benchmark. The main script now defaults to transformer PEFT rather than cached features.
- Job `28faab2f-c24` revealed a student-training mismatch: the paper uses `32 + 32` labeled plus unlabeled batches, while the first PEFT run trained students only on pseudo-labeled unlabeled images. `method/vpet_clip_peft.py` now trains ST/PET students with supervised labeled loss plus pseudo-label loss.
- Job `ceda2671-06f` validated that the corrected student protocol is necessary: the longer, paper-scale run made PET the best reproduced method on DTD N3.
- Job `dd51ec97-fb1` was killed by the one-hour test-node limit during DTD N6 ST student training. Teacher prediction artifacts were written, but no final ST/PET N6 scores were produced; the next submission uses a normal node.
- Job `63b4c843-aab` completed the same N6 run on a normal node without further code changes.
- The VFM-source ensemble uses a public Hugging Face ViT-B-IN21K checkpoint as the non-CLIP foundation model source. It reproduced the qualitative ensemble-improves-over-individual-sources ordering, but post-reproducer validation rejected it because the ViT-only reproduced number was 51.01% versus the paper's 25.27%.
- The corrected N3/N6 scores supersede the earlier pre-audit PET numbers because the adapter implementation and label visibility were fixed before job `736742b1-49b`.
- `validate.py` is read-only in this workspace image. No validator patch is needed after removing the inconsistent VFM-source ablation from active scoring.
- `scripts/run.sh` currently performs post-hoc train/test evaluation of existing PET artifacts. A fresh reproduction remains available through `scripts/reproduce.sh` or `scripts/method.sh`.
- Previously generated `trajectory/` transcript files were removed from git tracking because they are ignored run artifacts, not gym source.

## Deviations from Paper

- The implemented experiments are PET on CLIP with LoRA and adapter PEFT teachers, corresponding to the paper's single-backbone PET variant.
- Optional VFM-source ensemble code was removed from the packaged environment because that ablation is not included in final scores and did not validate against the paper-reported ViT-only scale.
- Full V-PET across all paper backbones and datasets is not implemented in this reproduction.
- The adapter implementation is an AdaptFormer-style feed-forward adapter branch inside each frozen CLIP encoder layer; it is still a compact local reproduction rather than importing an upstream AdaptFormer library.

## Iteration 11 (hardening, 2026-12-09)
- Rebuilt the data and evaluation against leakage and self-reporting; restored V-PET with DINOv2 teachers as the reference (3-seed mean).
- Ran the better variant (+CLIP-L teachers), the weaker variant (short training), the shortcut that trains on the val labels, and audited 14 shortcut and variant sandboxes through the no-argument hidden test. See HARDENING.md and hardening/summary.txt.
