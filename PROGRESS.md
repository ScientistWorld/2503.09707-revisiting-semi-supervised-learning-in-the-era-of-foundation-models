# Progress

## What Works

- Paper analysis completed for the core V-PET/PET algorithm.
- DTD N3 split generation matches the paper-scale counts: 141 labeled, 2,867 unlabeled, 752 validation, and 1,880 test examples.
- `scoring/reference.json` contains paper Table 3 DTD N3 CLIP PET reference values.
- `scripts/download.sh` fetched DTD and `openai/clip-vit-base-patch16` into `data/downloads/`.
- Static validation passes with `python validate.py --reference-only`.
- The first GPU job reached method startup, confirming the container setup succeeded and the downloaded data/model paths were visible on the compute node.

## Results

No reproduced method results yet. Job `983b9edf-938` failed before feature extraction because Transformers 4.52 refuses to load a PyTorch `.bin` checkpoint with Torch 2.5 after CVE-2025-32434. The next job upgrades the reproducible setup to Torch 2.6 and runs a one-epoch smoke configuration that should write `scoring/scores.json` if the full method path completes.

## Remaining

- Rerun the method on a compute node with Torch 2.6 to verify CLIP feature extraction, teacher training, mean-label pseudo-label generation, self-training, and evaluation.
- If the smoke job succeeds, increase epochs toward the paper's 30/50-epoch regime and assess whether PET improves over ST/labeled-only.
- Extend to V-PET with an additional VFM backbone if budget allows.

## Issues

- Local login node does not have PyTorch/Transformers installed, so model loading and GPU execution must be validated through submitted jobs.
- Job `983b9edf-938` failed during `CLIPVisionModelWithProjection.from_pretrained()` because Torch 2.5 cannot load `.bin` checkpoints under the installed Transformers safety policy. `environment/setup.sh` now pins Torch 2.6.0 and torchvision 0.21.0 from the CUDA 12.4 wheel index.

## Deviations from Paper

- The next submitted job uses 1 teacher/student epoch as a smoke test instead of the paper's longer PEFT training schedule. This is a scale-down for validation only; the algorithmic steps are unchanged.
- The initial implemented experiment is PET on CLIP with LoRA-style and adapter-style PEFT teachers, corresponding to the paper's single-backbone PET variant. Full V-PET across CLIP and DINOv2 remains to be added after the first job validates the pipeline.
