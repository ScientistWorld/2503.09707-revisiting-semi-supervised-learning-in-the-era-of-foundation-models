# Experiment Overview

## dtd_n3_clip_pet
Tests whether a few-shot semi-supervised classifier can improve DTD texture recognition when only three labeled examples per class are available and the rest of the training split is unlabeled. The experiment measures both final test accuracy and the pseudo-label source budget used to obtain that accuracy.

## dtd_n6_clip_pet
Tests the same DTD texture-recognition problem when six labeled examples per class are available. This checks whether gains from unlabeled data and pseudo-label ensembling persist when the labeled set is less scarce.

## dtd_n3_vfm_ensemble
Tests whether pseudo-labels from different pretrained visual backbones provide complementary information for DTD texture recognition. The experiment compares students trained from each pseudo-label source alone against a student trained from the averaged two-source pseudo-labels.
