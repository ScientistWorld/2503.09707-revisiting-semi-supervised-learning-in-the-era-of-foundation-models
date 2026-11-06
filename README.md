# Revisiting semi-supervised learning in the era of foundation models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2503.09707"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2503.09707-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2503.09707](https://arxiv.org/abs/2503.09707) |
|:---|:---|
| **Domain** | Computer Vision / Semi-Supervised Image Classification |
| **TL;DR** | The paper argues that SSL with vision foundation models should exploit diverse PEFT pseudo-labels, yielding a simple self-training baseline that improves few-shot classification. |

## Summary

The paper studies semi-supervised learning when models start from pretrained vision foundation backbones such as CLIP and DINOv2. It finds that PEFT on scarce labels is already highly competitive with traditional SSL methods, then builds on that observation by ensembling pseudo-labels from diverse PEFT/backbone teachers. The proposed V-PET pipeline converts teacher predictions to one-hot labels, averages those labels, and trains a final PEFT student on all pseudo-labeled examples. The main experiments use VTAB-style datasets where frozen foundation features are not already saturated.

## Problem

How should semi-supervised image classification be evaluated and improved when the learner starts from a strong pretrained vision foundation model rather than from random initialization?

## The paper's method

The paper proposes VFM-PEFT Ensemble Training (V-PET), a simple self-training approach for semi-supervised learning with vision foundation models. Its central claim is that diverse pseudo-labels from parameter-efficiently fine-tuned foundation models are strong enough to use without confidence filtering.

## Key results of the paper

- On the 12-setting benchmark, V-PET has the best average performance among the compared self-training and SSL methods in Table 3.
- On DTD 3-shot with CLIP LoRA, PET improves over ST from 58.94% to 63.35% Top-1, while V-PET reaches 65.59%.
- The paper reports that mean-label ensembling is more robust than averaging logits or probabilities because different VFM/PEFT teachers have incompatible confidence scales.

## Run it

```bash
pip install sciworld
sw research 2503.09707 --mode innovate --agent claude-code
sw evaluate 2503.09707
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

