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

## Results

The feature-head diagnostic run produced low one-epoch scores: LoRA labeled-only 6.06%, adapter labeled-only 3.19%, ST 6.44%, and PET mean-label 5.21%. These are retained only as evidence that the evaluator path works; they are not a successful reproduction. The next run uses actual transformer PEFT and should replace `scoring/scores.json`.

## Remaining

- Run the transformer-level PEFT implementation on a compute node to verify CLIP LoRA/adapter teacher training, mean-label pseudo-label generation, self-training, and evaluation.
- If the smoke job succeeds, increase epochs toward the paper's 30/50-epoch regime and assess whether PET improves over ST/labeled-only.
- Extend to V-PET with an additional VFM backbone if budget allows.

## Issues

- Local login node does not have PyTorch/Transformers installed, so model loading and GPU execution must be validated through submitted jobs.
- Job `983b9edf-938` failed during `CLIPVisionModelWithProjection.from_pretrained()` because Torch 2.5 cannot load `.bin` checkpoints under the installed Transformers safety policy. `environment/setup.sh` now pins Torch 2.6.0 and torchvision 0.21.0 from the CUDA 12.4 wheel index.
- Job `0db48536-89f` completed, but the feature-head shortcut was too weak for the DTD 3-shot benchmark. The main script now defaults to transformer PEFT rather than cached features.

## Deviations from Paper

- The next submitted job uses 15 supervised teacher epochs and 10 self-training epochs rather than the paper's 50/30 PEFT schedule. This is a scale-down for validation; the model-level PEFT and self-training procedure are preserved.
- The implemented experiment is PET on CLIP with LoRA and adapter PEFT teachers, corresponding to the paper's single-backbone PET variant. Full V-PET across CLIP and DINOv2 remains to be added after the PEFT pipeline validates.
