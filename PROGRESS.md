# Progress

## What Works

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

## Results

The feature-head diagnostic run produced low one-epoch scores: LoRA labeled-only 6.06%, adapter labeled-only 3.19%, ST 6.44%, and PET mean-label 5.21%. These are retained only as evidence that the evaluator path works; they are not a successful reproduction. The next run uses actual transformer PEFT and should replace `scoring/scores.json`.

The 15/10-epoch transformer PEFT run produced: labeled-only LoRA 47.34%, labeled-only adapter 49.68%, ST 42.87%, PET mean-label 44.52%. This qualifies as `method_runs` because the paper's PEFT/pseudo-label/self-training computation executed, and PET improved over ST, but it is not `core_claim` because PET still trails labeled-only PEFT.

The 50/30-epoch transformer PEFT run produced: labeled-only LoRA 55.64%, labeled-only adapter 57.34%, ST 55.96%, PET mean-label 58.19%. This supports `core_claim`: the paper's mean-label pseudo-label ensemble improves over both labeled-only PEFT teachers and single-source self-training on DTD N3. The reproduced absolute accuracy is lower than the paper's 63.35% PET number but has the same method ordering needed for the central claim.

## Remaining

- Run DTD N6 with the same transformer-level PEFT implementation to test whether the core claim persists at the second DTD shot count reported in Table 3.
- Extend to V-PET with an additional VFM backbone if budget allows.

## Issues

- Local login node does not have PyTorch/Transformers installed, so model loading and GPU execution must be validated through submitted jobs.
- Job `983b9edf-938` failed during `CLIPVisionModelWithProjection.from_pretrained()` because Torch 2.5 cannot load `.bin` checkpoints under the installed Transformers safety policy. `environment/setup.sh` now pins Torch 2.6.0 and torchvision 0.21.0 from the CUDA 12.4 wheel index.
- Job `0db48536-89f` completed, but the feature-head shortcut was too weak for the DTD 3-shot benchmark. The main script now defaults to transformer PEFT rather than cached features.
- Job `28faab2f-c24` revealed a student-training mismatch: the paper uses `32 + 32` labeled plus unlabeled batches, while the first PEFT run trained students only on pseudo-labeled unlabeled images. `method/vpet_clip_peft.py` now trains ST/PET students with supervised labeled loss plus pseudo-label loss.
- Job `ceda2671-06f` validated that the corrected student protocol is necessary: the longer, paper-scale run made PET the best reproduced method on DTD N3.
- Job `dd51ec97-fb1` was killed by the one-hour test-node limit during DTD N6 ST student training. Teacher prediction artifacts were written, but no final ST/PET N6 scores were produced; the next submission uses a normal node.

## Deviations from Paper

- The submitted DTD N6 expansion uses the paper's 50 supervised teacher epochs and 30 self-training epochs for PEFT.
- The implemented experiment is PET on CLIP with LoRA and adapter PEFT teachers, corresponding to the paper's single-backbone PET variant. Full V-PET across CLIP and DINOv2 remains to be added after the PEFT pipeline validates.
