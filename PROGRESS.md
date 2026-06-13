# Progress

## What Works

- Paper analysis completed for the core V-PET/PET algorithm.
- DTD N3 split generation matches the paper-scale counts: 141 labeled, 2,867 unlabeled, 752 validation, and 1,880 test examples.
- `scoring/reference.json` contains paper Table 3 DTD N3 CLIP PET reference values.
- `scripts/download.sh` fetched DTD and `openai/clip-vit-base-patch16` into `data/downloads/`.
- Static validation passes with `python validate.py --reference-only`.

## Results

No reproduced method results yet. The first compute job will run the method with a short 8-epoch smoke configuration and write `scoring/scores.json`.

## Remaining

- Run the method on a compute node to verify CLIP feature extraction, teacher training, mean-label pseudo-label generation, self-training, and evaluation.
- If the smoke job succeeds, increase epochs toward the paper's 30/50-epoch regime and assess whether PET improves over ST/labeled-only.
- Extend to V-PET with an additional VFM backbone if budget allows.

## Issues

- Local login node does not have PyTorch/Transformers installed, so model loading and GPU execution must be validated through a submitted job.

## Deviations from Paper

- The first submitted job uses 8 teacher/student epochs as a smoke test instead of the paper's longer PEFT training schedule. This is a scale-down for validation only; the algorithmic steps are unchanged.
- The initial implemented experiment is PET on CLIP with LoRA-style and adapter-style PEFT teachers, corresponding to the paper's single-backbone PET variant. Full V-PET across CLIP and DINOv2 remains to be added after the first job validates the pipeline.
