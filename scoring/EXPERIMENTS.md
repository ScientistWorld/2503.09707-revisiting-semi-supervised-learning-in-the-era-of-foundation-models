# Experiment Overview

## dtd_n3_clip_ssl
Few-shot semi-supervised texture recognition with 3 labeled images per class plus the unlabeled
training pool; the final classifier is a parameter-efficiently adapted CLIP ViT-B/16. Establishes
whether the unlabeled images add accuracy beyond what the scarce labels alone give, measured as
top-1 accuracy on the 1880 official DTD test images and as accuracy on the hardest quarter of
classes.

## dtd_n6_clip_ssl
The same problem with 6 labeled images per class. Checks that the gain from unlabeled data
persists when labels are less scarce and the labeled-only baseline is stronger.
