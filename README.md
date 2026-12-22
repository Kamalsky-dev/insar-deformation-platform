# InSAR Deformation Platform (`geoml`)

A cloud-native machine learning platform for Earth observation. Its first task is
detecting volcanic ground deformation in Sentinel-1 InSAR interferograms.

The project focuses on the engineering side: a custom multi-branch fusion network,
reproducible training tracked in MLflow, tested code with CI, and a serving stack that
scales from one laptop to a Kubernetes cluster.

> Work in progress. See [docs/roadmap.md](docs/roadmap.md) for what is done and what is
> next, and [docs/architecture.md](docs/architecture.md) for how the pieces fit.

## Problem and data

- **Task:** given a wrapped interferogram and its coherence, decide whether it shows
  ground deformation and where (classification plus segmentation).
- **Dataset:** [Hephaestus](https://github.com/Orion-AI-Lab/Hephaestus) (Bountos et al.,
  CVPR EarthVision 2022). 19,919 expert-annotated Sentinel-1 interferograms over 44
  volcanoes, from the COMET LiCSAR system. MIT licensed.
- **No data needed to start:** a physics-based synthetic generator (Mogi point source
  plus turbulent atmosphere) produces labelled interferograms, so tests, CI and smoke
  training run anywhere.

## Results so far

On the Hephaestus test split (22,825 non-empty patches, 2.1 % with deformation), each run
taking about 12 minutes on a laptop GPU:

| Encoder | F1 | AUROC | AUPRC | Seg IoU |
|---|---|---|---|---|
| Small CNN, from scratch | 0.62 | 0.948 | 0.623 | 0.262 |
| ResNet-18, ImageNet weights | 0.61 | **0.976** | **0.668** | **0.281** |

Both are below the paper's pretrained baselines (F1 0.82); [docs/results.md](docs/results.md)
explains the gap and why F1 did not move while the ranking metrics did.

On LiCSAR windows (77 km around each volcano, 16 % of test windows with deformation), true
wrapped phase and coherence detect deformation as well as the RGB preview, not better:
test AUPRC 0.838 against 0.843.

## Real data

```powershell
geoml download hephaestus     # 12 GB, resumable
geoml convert hephaestus      # zip -> one sharded Zarr datacube, about 5 minutes
geoml train --config configs/hephaestus.yaml
```

True wrapped phase and coherence for the same annotations, read from LiCSAR (needs the
annotations and split from the step above, and `pip install -e ".[geo]"`):

```powershell
geoml download licsar         # windowed reads from CEDA, under an hour, resumable
geoml convert licsar          # one 2.2 GB Zarr cube of georeferenced windows
geoml licsar-preview --positives --out licsar_preview.png
geoml train --config configs/licsar-phase.yaml
```

## Serving

Export the trained model to ONNX (checked against PyTorch on export), then serve it. The
service needs no PyTorch and takes LiCSAR products as published:

```powershell
pip install -e ".[serve]"
geoml export --checkpoint artifacts/best.pt --out models/insar-licsar
geoml serve --model models/insar-licsar --port 8000   # docs at http://127.0.0.1:8000/docs
curl.exe -F phase=@20190313_20190921.geo.diff_pha.tif -F coherence=@20190313_20190921.geo.cc.tif http://127.0.0.1:8000/predict
```

`/predict` returns the verdict, the score and per-tile scores; `/predict/map` returns a
Cloud-Optimized GeoTIFF of the deformation probability on the multilooked grid.
`/metrics` exposes request counts, latency, tiles and the score distribution for Prometheus.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# Pick the torch build for your GPU (CUDA 12.8 shown) or drop --index-url for CPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[train,dev]"
pytest
geoml synth-preview --out preview.png      # look at the synthetic data
geoml train --config configs/synthetic.yaml train.epochs=5
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```

Any config value can be overridden on the command line with a dotted key, for example
`train.batch_size=16 model.modality_dropout=0.5`.

## Repository layout

```
src/geoml/
  data/        datasets, synthetic generator, phase-aware transforms
  models/      multi-branch fusion network, model registry
  training/    training loop, losses, metrics, MLflow tracking
  serving/     ONNX export, ONNX Runtime engine, FastAPI service
  cli.py       `geoml` command line entry point
configs/       YAML experiment configs
tests/         unit and smoke tests (run in CI on CPU)
docs/          architecture and roadmap
```
