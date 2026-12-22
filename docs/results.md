# Results

## Data fix: reprocessed LiCSAR products (2026-12-22)

The Hephaestus polygons were drawn on LiCSAR previews that are the GeoTIFF at 30 %. Since
2026-08-21 LiCSAR caps preview width, and CEDA now serves regenerated previews for some
products. A check of all 5,761 interferograms in the datacube against round(0.3 × GeoTIFF
size):

- 5,426 previews match exactly, and 237 differ by one pixel in height (a rounding
  difference with no effect, since the scale comes from the width).
- **98 are different images** (46 at full resolution, the rest about 400 px wide), all in
  the training split, 8 of them positives (6 in 083D_12636_131313, 2 in 144A_SM_REUN_S6).
- All 1,796 validation and test windows match, so **every test metric in this file
  stands**.

`fetch_one` took the polygon scale from the served preview, so the 8 positives were trained
with **empty masks**: the polygons landed outside the window. Remapping them with the 30 %
rule shows the 6 in 083D fall on no-data areas of today's GeoTIFF, so LiCSAR reprocessed
those products, not just their previews, and the labels cannot be placed on them with
confidence. The 2 in 144A land on valid data but are skipped with the rest, by the same rule. The fetch step now skips any interferogram whose preview is not the 30 % image
and lists it in `regenerated.json`; polygons always use the 30 % scale. The rebuilt datacube
has 5,663 windows. The models below were trained before the fix, on the 98 windows
included: 0.5 % of training positives with empty masks, and 98 RGB-baseline inputs at a
different resolution. Not retrained.

## Quantization and the browser demo (2026-12-22)

`geoml quantize` turns the exported phase + coherence model into two smaller variants and
scores all three with the training metrics on the 898 held-out test windows, at the
threshold tuned on val with the fp32 model (0.846):

- **fp16 weights:** weights stored as float16 with a `Cast` back to float32 in the graph,
  so the arithmetic stays float32 and the model runs on every ONNX Runtime backend.
- **int8:** static post-training quantization in QDQ format with ONNX Runtime: int8 weights
  per output channel, uint8 activations, ranges calibrated on 128 training windows (half
  positive) with a moving-average min-max.

| Variant | Size | Time / tile, 1 thread | F1 | AUROC | AUPRC | Seg IoU | Max \|Δ P\| vs fp32 | Decisions changed |
|---|---|---|---|---|---|---|---|---|
| fp32 | 102.2 MB | 254 ms | 0.759 | 0.923 | 0.838 | 0.422 | | |
| fp16 weights | 51.6 MB | 260 ms | 0.759 | 0.923 | 0.838 | 0.422 | 0.002 | 0 of 898 |
| int8 | 25.8 MB | 128 ms | 0.766 | 0.924 | 0.840 | 0.423 | 0.206 | 6 of 898 |

Timing is one 384 x 384 tile, batch 1, ONNX Runtime 1.32 on one thread of a laptop CPU.

What this shows:

- **int8 costs nothing measurable.** Every metric moves by less than 0.01, far inside the
  noise of 148 positives. The largest change in a window's score is 0.21, and 6 decisions
  flip (0.7 %).
- **int8 is 4x smaller and 2x faster**, because ONNX Runtime fuses the QDQ pairs into
  integer convolutions. fp16 weights halve the download but not the compute.
- The fp32 ONNX numbers match the PyTorch evaluation of the same checkpoint (F1 0.756,
  AUPRC 0.838, IoU 0.426) up to float16 storage of the phase in the cube and bf16 autocast
  in training-time evaluation.

**The browser demo** ships the int8 model. On a full Hawaiʻi frame (2,796 x 2,553 pixels,
20 tiles), ONNX Runtime Web on one WebAssembly thread takes 12 s on a laptop. Compared with
the Python engine on the same files and model, the frame score agrees to 3e-9, tile scores
to 0.004, and 2,815 against 2,813 of 1.78 million pixels are above the threshold: the int8
kernels round slightly differently when the float inputs differ in the last bits.
`tests/test_web.py` checks the JavaScript multilooking, tiling and blending weights against
the Python with Node.

## LiCSAR windows: true phase and coherence against the RGB preview (2026-12-22)

Data: `geoml download licsar` and `geoml convert licsar` (see
[licsar.py](../src/geoml/data/licsar.py)). For each selected Hephaestus interferogram, a
768 x 768 window (about 77 km) around the volcano is read from the LiCSAR GeoTIFFs and
multilooked 2x to 384 x 384 pixels at about 200 m. Each window holds wrapped phase,
coherence, the LiCSAR PNG preview resampled onto the same grid, and a mask drawn from the
annotation polygons. 5,761 of 5,819 selected interferograms were fetched: 56 are no longer on
CEDA and 2 are corrupt there.

| Split | Frames | Windows | With deformation |
|---|---|---|---|
| Train | 35 | 3,965 | 1,509 (38 %) |
| Val | 3 held out | 898 | 148 (16 %) |
| Test | same 3, other interferograms | 898 | 148 (16 %) |

Two runs that differ **only in the input**: same windows, the same ImageNet ResNet-18 encoder
per input, 20 epochs, checkpoint chosen by val AUPRC, threshold tuned on val.

| Test split | F1 | Precision | Recall | AUROC | AUPRC | Seg IoU |
|---|---|---|---|---|---|---|
| RGB preview ([licsar-rgb.yaml](../configs/licsar-rgb.yaml)) | **0.783** | 0.827 | 0.743 | **0.929** | **0.843** | 0.283 |
| Phase + coherence ([licsar-phase.yaml](../configs/licsar-phase.yaml)) | 0.756 | 0.819 | 0.703 | 0.923 | 0.838 | **0.426** |

On val, the phase model with coherence removed (same weights) scores AUPRC 0.847 against
0.853 with it, and F1 0.742 against 0.784.

**Cost:** RGB 9 minutes (174 samples/s, 2.3 GB GPU memory, 15.4M parameters); phase and
coherence 15 minutes (102 samples/s, 3.9 GB, 26.5M parameters, one encoder per input).

What this shows:

- **Detection is a tie.** The AUROC and AUPRC gaps (0.006 and 0.005) are far smaller than
  the noise of a test set with 148 positives, and so is the F1 gap. True phase and coherence
  do not detect deformation better than the RGB preview at this resolution.
- **Coherence adds little.** Removing it changes val AUPRC by 0.006. Low coherence already
  shows as noisy phase, so the phase encoder sees most of what coherence says.
- **Segmentation looks better with phase, with a caveat.** Test IoU is 0.426 against 0.283,
  but the RGB checkpoint was picked at epoch 4, when its segmentation was still poor; its
  later epochs reach val IoU 0.44 to 0.46, about the same as the phase model. Checkpoints
  are chosen by classification AUPRC, so this comparison is not a fair test of segmentation.
- **Why there is no gain.** The preview is a deterministic rendering of the same filtered
  phase, and the annotators drew their polygons on it, so the two inputs carry nearly the
  same information. An ImageNet encoder also suits RGB colour better than (sin, cos) channels
  fed through an adapted first layer.

The value of the LiCSAR path is elsewhere: windows are georeferenced (each sample stores
its affine transform in EPSG:4326), the model now reads LiCSAR's own products instead of
images rendered for people, and the same code can fetch any frame and date, labelled or
not. That is what serving (phase 3) and self-supervised pretraining on unlabelled
interferograms need.

These numbers are not comparable with the Hephaestus patch results below or with the
paper: the samples are 77 km windows instead of 224-pixel patches at about 333 m, and the
test set is 16 % positive.

## Hephaestus, pretrained encoder (`hephaestus-pretrained-resnet18`, 2026-12-21)

Config: [configs/hephaestus-pretrained.yaml](../configs/hephaestus-pretrained.yaml). One
change from the main run below: the small CNN encoder is replaced by ResNet-18 with the
torchvision ImageNet weights (`resnet18.tv_in1k`, the starting point of the paper's best
ResNet-18 baseline). Inputs use ImageNet normalisation and the encoder trains at a tenth of
the learning rate of the new layers (1e-4 against 1e-3). Data, sampling, epochs, loss,
checkpoint selection (val AUPRC) and the threshold rule are unchanged. 15.4M parameters.

| Split | Model | F1 | Precision | Recall | AUROC | AUPRC | Seg IoU |
|---|---|---|---|---|---|---|---|
| Val | from scratch | 0.648 | 0.620 | 0.678 | 0.934 | 0.622 | 0.236 |
| Val | **pretrained** | 0.653 | 0.653 | 0.653 | 0.975 | 0.662 | 0.267 |
| Test | from scratch | **0.619** | 0.570 | 0.677 | 0.948 | 0.623 | 0.262 |
| Test | **pretrained** | 0.609 | 0.619 | 0.598 | **0.976** | **0.668** | **0.281** |

**Cost:** 549 samples/s and 982 MB peak GPU memory on the same RTX 4060 Laptop GPU;
12 minutes in total, about the same as from scratch.

What changed, and what did not:

- **Ranking got clearly better.** Test AUROC rose from 0.948 to 0.976 and AUPRC from
  0.623 to 0.668, and segmentation IoU from 0.262 to 0.281. These numbers do not depend
  on a threshold, so the pretrained features do separate deformation from noise better.
- **F1 at the chosen threshold did not.** Test F1 is 0.609 against 0.619: precision went
  up, recall went down. The threshold tuned on val is 0.9996, so the model's
  probabilities are saturated near 0 and 1. Picked from only 118 val positives, a threshold
  that far out does not carry over well to test.
- **The model overfits after epoch 5.** Training classification loss falls to about 0.005,
  while val AUPRC peaks at 0.66 in epoch 5 and then drifts down to 0.27 by epoch 12. Checkpoint
  selection keeps epoch 5, but most of the run is spent memorising the 1,614 training
  positives, each of which is seen about 45 times.
- **On the paper's class balance** (7 % positives instead of 2.1 %), this run's recall
  (0.60) and false-positive rate (0.78 %) give precision about 0.85 and F1 about 0.70,
  against 0.74 for the from-scratch run. The paper's ResNet-18 reports F1 0.82, so a gap remains.

The pretrained encoder is the better model by the threshold-free metrics. The next limit is
the small number of positive examples and how the decision threshold is chosen, not the
encoder. Changes that address that (shorter schedule or early stopping, stronger
augmentation, label smoothing or calibration before picking the threshold) are candidates
for a later run. True phase and coherence from LiCSAR (phase 2b) would also add information
that the RGB renderings do not carry.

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
