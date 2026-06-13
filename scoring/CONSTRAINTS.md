# Scientist Constraints

## Model
For `dtd_n3_clip_pet` and `dtd_n6_clip_pet`, use `openai/clip-vit-base-patch16` as the frozen vision foundation backbone. The paper's claim is about semi-supervised adaptation and pseudo-label use, not about replacing the backbone with a larger or more recent model.

For `dtd_n3_vfm_ensemble`, the scored student must remain `openai/clip-vit-base-patch16`. Additional pretrained backbones may be used only as pseudo-label teacher sources and must be counted in `pseudo_label_sources`.

## Data
Use DTD split 1 with exactly N labeled examples per class selected by seed 0 from the official training split, where N is 3 or 6 according to the experiment name. The remaining official training images are unlabeled. Do not add external labeled texture data, and do not use validation or test labels for training.

## Pseudo-Label Budget
Report `pseudo_label_sources` for every scored method. A method that uses extra teachers, extra backbones, or extra independently trained pseudo-label generators must count them.

The evaluator derives `pseudo_label_sources` from `metadata.metrics.<method>.pseudo_label_source_ids` when source IDs are present and checks consistency with any reported count. Future submissions must keep teacher/source identifiers in metadata so this constraint can be audited from run artifacts.

## Compliance Checklist
- [ ] Backbone is `openai/clip-vit-base-patch16`
- [ ] Any extra VFM is used only as a teacher source unless the experiment explicitly permits it
- [ ] Dataset is DTD split 1
- [ ] Labeled subset uses the experiment's shot count with seed 0
- [ ] Test labels are used only by `scripts/evaluate.sh`
- [ ] `pseudo_label_source_ids` lists every pseudo-label teacher used
