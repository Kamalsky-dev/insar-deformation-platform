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

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# Pick the torch build for your GPU (CUDA 12.8 shown) or drop --index-url for CPU
pip install torch --index-url https://download.pytorch.org/whl/cu128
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
  cli.py       `geoml` command line entry point
configs/       YAML experiment configs
tests/         unit and smoke tests (run in CI on CPU)
docs/          architecture and roadmap
```
