# InSAR Deformation Platform (`geoml`)

Deep learning that finds volcanic ground deformation in Sentinel-1 radar interferograms,
from raw LiCSAR products to a quantized model that runs in a web browser.

**[Live demo](https://kamalsky-dev.github.io/insar-deformation-platform/)**: pick a real
interferogram from the LiCSAR archive and watch the model map deformation on your own
machine. No server and no GPU; the int8 model runs on WebAssembly in about 12 seconds per
frame on a laptop.

![The demo on a Hawaiʻi interferogram: cyan lines are the expert outlines, yellow is where the model finds deformation](docs/img/demo.jpg)

## What it does

An interferogram compares two radar images of the same place taken days or months apart.
Each colour cycle (a fringe) is about 2.8 cm of ground motion towards or away from the
satellite. Concentric fringes around a volcano often mean magma moving underground. The
model reads wrapped phase and coherence and returns two things: a score for whether there
is deformation, and a per-pixel map of where it is.

- **Data:** expert labels from [Hephaestus](https://github.com/Orion-AI-Lab/Hephaestus)
  (Bountos et al., CVPR EarthVision 2022): 19,919 annotated interferograms over 44
  volcanoes. The project re-reads the true phase and coherence for those labels from the
  [COMET LiCSAR](https://comet.nerc.ac.uk/COMET-LiCS-portal/) GeoTIFFs, with windowed HTTP
  reads, into a georeferenced Zarr datacube.
- **Model:** a multi-branch fusion network with one ImageNet-pretrained ResNet-18 encoder
  per input, cross-modal attention between them, modality dropout, an FPN decoder for the
  mask and an attention-pooled classifier.
- **Evaluation:** test frames are held out entirely (Hawaiʻi and two frames over the Campi
  Flegrei and Vesuvius area). The checkpoint and the decision threshold are chosen on
  validation only.
- **Serving:** ONNX export with a parity check, static int8 quantization, an ONNX Runtime
  engine that tiles and stitches whole frames, a FastAPI service with Prometheus metrics,
  and the browser demo.

## Results

Held-out LiCSAR test windows (898 windows, 148 with deformation):

| Model | Size | Time per tile, 1 CPU thread | F1 | AUROC | AUPRC | Pixel IoU |
|---|---|---|---|---|---|---|
| fp32 (ONNX export) | 102 MB | 254 ms | 0.759 | 0.923 | 0.838 | 0.422 |
| fp16 weights | 52 MB | 260 ms | 0.759 | 0.923 | 0.838 | 0.422 |
| **int8, static QDQ (in the demo)** | **26 MB** | **128 ms** | 0.766 | 0.924 | 0.840 | 0.423 |

int8 is 4× smaller and 2× faster with no measurable loss: 6 of 898 decisions change, and
the metric differences are well inside the noise of 148 positives. The browser reproduces
the Python engine on a full frame to within 3e-9 on the frame score.

Other findings, with details in [docs/results.md](docs/results.md):

- True wrapped phase and coherence detect deformation **as well as** the RGB preview images,
  not better (test AUPRC 0.838 against 0.843), but they segment it better (IoU 0.43 against
  0.28).
- On the original Hephaestus patches, an ImageNet-pretrained encoder lifts AUROC from 0.948
  to 0.976 over training from scratch. Both runs stay below the paper's F1 of 0.82, and
  the results doc explains why the numbers are not directly comparable.

## How this relates to published work

The data, the labels and the split come from Hephaestus, and the LiCSAR products from
COMET. Pretrained ResNet baselines follow the Hephaestus paper. The fusion architecture,
the LiCSAR datacube, the controlled RGB-against-phase comparison, the quantization study
and the browser deployment are this project's own. All results are single runs with one
seed.

## Try it locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# Pick the torch build for your GPU (CUDA 12.8 shown) or drop --index-url for CPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[train,geo,serve,dev]"
pytest
python -m http.server -d web 8000     # the demo, at http://127.0.0.1:8000
```

No data is needed for the tests: a physics-based synthetic generator (Mogi source plus
turbulent atmosphere) produces labelled interferograms, so tests, CI and smoke training run
anywhere:

```powershell
geoml synth-preview --out preview.png
geoml train --config configs/synthetic.yaml train.epochs=5
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```

## Reproduce the results

```powershell
geoml download hephaestus     # 12 GB, resumable
geoml convert hephaestus      # zip -> one sharded Zarr datacube
geoml download licsar         # windowed reads of phase and coherence from CEDA, resumable
geoml convert licsar          # one 2.2 GB Zarr cube of georeferenced windows
geoml train --config configs/licsar-phase.yaml
geoml export --checkpoint artifacts/best.pt --out models/insar-licsar
geoml quantize                # fp16 and int8 variants, scored on the test windows
geoml demo                    # the demo's model, gallery and pair list, into web/
```

Any config value can be overridden on the command line with a dotted key, for example
`train.batch_size=16 model.modality_dropout=0.5`.

## Prediction API

```powershell
geoml serve --model models/insar-licsar-int8 --port 8000   # docs at http://127.0.0.1:8000/docs
curl.exe -F phase=@20190313_20190921.geo.diff_pha.tif -F coherence=@20190313_20190921.geo.cc.tif http://127.0.0.1:8000/predict
```

`/predict` returns the verdict, the score and per-tile scores. `/predict/map` returns a
Cloud-Optimized GeoTIFF of the deformation probability. `/healthz` and `/readyz` are for
orchestrators, and `/metrics` exposes request counts, latency, tiles and the score
distribution for Prometheus.

## Repository layout

```
src/geoml/
  data/        Hephaestus and LiCSAR pipelines, synthetic generator, phase-aware transforms
  models/      multi-branch fusion network, pluggable timm encoders
  training/    training loop, losses, metrics, MLflow tracking
  serving/     ONNX export, quantization, ONNX Runtime engine, FastAPI service
  demo.py      builds the browser demo's assets
  cli.py       `geoml` command line entry point
web/           the browser demo (static; deployed to GitHub Pages)
configs/       YAML experiment configs
tests/         unit, smoke and parity tests (run in CI on CPU)
docs/          architecture, results and roadmap
```

## Credits

- Interferograms: COMET LiCSAR (Lazecký et al., 2020, *Remote Sensing* 12(15), 2430),
  containing modified Copernicus Sentinel-1 data, served by
  [CEDA](https://www.ceda.ac.uk/).
- Labels and split: Hephaestus (Bountos, Papoutsis, Michail, Karavias, Elias, Parcharidis,
  *Hephaestus: A large scale multitask dataset towards InSAR understanding*, CVPR
  Workshops 2022).
- The demo uses [ONNX Runtime Web](https://onnxruntime.ai/),
  [geotiff.js](https://geotiffjs.github.io/), [Leaflet](https://leafletjs.com/),
  OpenStreetMap and OpenTopoMap.

A research project, not a warning system. For volcanic hazards, follow the local volcano
observatory.

## License

MIT, see [LICENSE](LICENSE). The data and labels keep their own licenses.
