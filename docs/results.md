# Results

## Hephaestus, main run (`hephaestus-main`, 2026-12-21)

Config: [configs/hephaestus.yaml](../configs/hephaestus.yaml). Multi-branch fusion network
with one modality (RGB-rendered interferogram), 7.7M parameters, trained from scratch.
12 epochs of 24,000 samples, 25 % positives per epoch, bf16. Checkpoint chosen by val AUPRC;
decision threshold (0.87) tuned on val and applied unchanged to test.

| Split | Patches (non-empty) | Positives | F1 | Precision | Recall | AUROC | AUPRC | Seg IoU |
|---|---|---|---|---|---|---|---|---|
| Val | 5,725 | 118 | 0.648 | 0.620 | 0.678 | 0.934 | 0.622 | 0.236 |
| Test | 22,825 | 473 | **0.619** | 0.570 | 0.677 | **0.948** | **0.623** | 0.262 |

Precision, recall and F1 are for the deformation class. Seg IoU is over all pixels of the split.

**Cost:** 570 samples/s and 703 MB peak GPU memory on an RTX 4060 Laptop GPU; about
10 minutes of training. The 8 GB card is far from its limit at this size.

## Comparison with the paper (one comparison, no reruns)

The paper (Bountos et al., 2022, Table 4) reports F1 82.2 % for ResNet-18 with ImageNet
weights, 79.5 % for ResNet-18 with MoCo weights, and 82.2 % for a Swin model pretrained on
synthetic InSAR. **This run is below those numbers.** Two differences make the gap smaller
than it looks, and one is real:

- **Different class balance in the test set.** The paper's Table 3 test set has 593
  positives against 7,803 negatives (7 % positive). The public split file used here has
  473 positives in 22,825 non-empty patches (2.1 %). Precision falls as positives get rarer, even for
  the same classifier. With this run's recall (0.68) and false-positive rate (1.1 %),
  the paper's class balance would give precision around 0.83 and F1 around 0.74.
- **The paper does not say whether its precision and recall are per class or averaged.**
  A macro average over both classes would be much higher than the deformation-class
  numbers reported here.
- **Real gap: no pretraining.** All three paper baselines start from pretrained weights.
  This model starts from random weights and sees only 1,614 positive patches. Val AUPRC
  peaked at epoch 4 and then plateaued, which fits a model that has run out of positive
  examples to learn from. A pretrained backbone is the one targeted change worth making.

## Synthetic data (`synthetic-baseline`)

5 epochs, 2,048 synthetic interferograms: val F1 0.968, AUROC 0.995, seg IoU 0.65, peak
GPU memory 720 MB. Removing coherence at inference changes F1 by 0.005, which is expected:
in the synthetic generator coherence carries no information about deformation.
