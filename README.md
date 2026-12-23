# InSAR Deformation Platform (`geoml`)

Deep learning that finds volcanic ground deformation in Sentinel-1 radar interferograms,
from raw LiCSAR products to a quantized model that runs **in a web browser** and **scales out
with Dask on Kubernetes**.

**[Live demo](https://kamalsky-dev.github.io/insar-deformation-platform/)**: pick a real
interferogram from the LiCSAR archive and watch the model map deformation on your own
machine. No server and no GPU; the int8 model runs on WebAssembly in about 12 seconds per
frame on a laptop.

**[Scaling and deployment](#scaling-and-deployment)**: the same model scores long lists of
interferograms in parallel, on a laptop or on a cluster that adds workers while there is work
and removes them afterwards. On a 6-core laptop: 1,337 full frames per hour with 1 worker,
5,708 with 6.

![The demo on a Hawaiʻi interferogram: cyan lines are the expert outlines, yellow is where the model finds deformation](docs/img/demo.jpg)

## What it does

An interferogram compares two radar images of the same place taken days or months apart.
Each colour cycle (a fringe) is about 2.8 cm of ground motion towards or away from the
satellite. Concentric fringes around a volcano often mean magma moving underground. The
model reads wrapped phase and coherence and returns two things: a score for whether there
is deformation, and a per-pixel map of where it is.

![Network architecture: phase and coherence each go through a ResNet-18 encoder, are fused at four scales (concatenation at strides 4 and 8, cross-modal attention at 16 and 32), and feed an FPN mask decoder and an attention-pooled window score](web/img/architecture.svg)

- **Data:** expert labels from [Hephaestus](https://github.com/Orion-AI-Lab/Hephaestus)
  (Bountos et al., CVPR EarthVision 2022): 19,919 annotated interferograms over 44
  volcanoes. The project re-reads the true phase and coherence for those labels from the
  [COMET LiCSAR](https://comet.nerc.ac.uk/COMET-LiCS-portal/) GeoTIFFs, with windowed HTTP
  reads, into a georeferenced Zarr datacube. The Hephaestus authors did this first and at
  much larger scale in [Thalia](https://github.com/Orion-AI-Lab/Thalia); this is a smaller,
  independently built version.
- **Model:** a multi-branch fusion network with one ImageNet-pretrained ResNet-18 encoder
  per input, cross-modal attention between them (as in TransFuser), modality dropout (as in
  ModDrop), an FPN decoder for the mask and an attention-pooled classifier.
- **Evaluation:** test frames are held out entirely (Hawaiʻi and two frames over the Campi
  Flegrei and Vesuvius area). The checkpoint and the decision threshold are chosen on
  validation only.
- **Serving:** ONNX export with a parity check, static int8 quantization, an ONNX Runtime
  engine that tiles and stitches whole frames, a FastAPI service with Prometheus metrics,
  Dask batch jobs, and the browser demo.

## Scaling and deployment

![Three charts measured on one laptop: batch throughput rises from 1,337 to 5,708 frames per hour between 1 and 6 Dask workers, the API's 95th percentile response time falls from 3.0 to 0.6 seconds between 1 and 6 replicas, and the number of workers rises from 1 to 6 when frames arrive and returns to 1 when they are done](web/img/scaling.svg)

The same code runs in all three places; only the command differs:

```powershell
geoml batch deploy/scenes.csv --out results --min-workers 1 --max-workers 6   # this machine
docker compose up --build --scale worker=4                                    # containers
kubectl apply -k deploy/k8s                                                   # a cluster
```

On Kubernetes, 1 to 20 Dask workers and 1 to 10 API replicas follow the CPU load, and the
cloud adds machines when they no longer fit. A run can be stopped and continued, and if a
machine disappears its frames go to the others.

Measured on one laptop and tested on a simulated three-machine Kubernetes cluster in
[GitHub Actions](.github/workflows/deploy.yml). It has not run on a paid cloud cluster, and
nothing is hosted besides the browser demo. The numbers, the cloud commands and the limits
are in [docs/scaling.md](docs/scaling.md).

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
  not better (test AUPRC 0.838 against 0.843). The segmentation gap (IoU 0.43 against 0.28)
  is not a fair test yet: checkpoints were chosen by classification AUPRC, and later RGB
  epochs reach a similar validation IoU.
- On the original Hephaestus patches, an ImageNet-pretrained encoder lifts AUROC from 0.948
  to 0.976 over training from scratch. Both runs stay below the paper's F1 of 0.82, and
  the results doc explains why the numbers are not directly comparable.

## How this relates to published work

The labels, the frame split and the original patches come from Hephaestus, the
interferograms from COMET LiCSAR, and the pretrained ResNet baselines follow the Hephaestus
paper. Re-reading the georeferenced LiCSAR phase and coherence behind the Hephaestus labels
was done first, and at far larger scale, by Thalia (Papadopoulos et al.), from the
Hephaestus authors. This project builds its own smaller datacube differently: windowed HTTP
reads of only the needed area from CEDA, Hephaestus polygons mapped onto the GeoTIFF grid
with LiCSAR's 30 % preview rule (skipping products LiCSAR has reprocessed since annotation),
2x multilooking, and the RGB preview kept on the same grid.

That grid makes a controlled comparison possible: same windows and model, only the input
changes, RGB preview against true phase and coherence. To our knowledge this has not been
published before; earlier input studies compared numeric phase layouts (Gaddes et al.).

The fusion network adapts established techniques to phase and coherence: per-modality
encoders with joint cross-modal attention as in TransFuser, missing-modality handling in the
spirit of mmFormer, and ModDrop-style modality dropout. The volcanic-InSAR models we know of
use one input or stack inputs as channels.

The int8 model uses ONNX Runtime's standard static quantization, and we know of no
published quantization study of an InSAR deformation detector. COMET already publishes CNN
deformation maps for LiCSAR volcano interferograms, computed on its servers (Biggs et al.);
the demo instead fetches LiCSAR products from CEDA and runs the whole pipeline in the
browser. Other projects already run InSAR and SAR models in the browser on bundled data.

All results are single runs with one seed. These comparisons come from a literature and
code search in December 2026, not a systematic review.

## Try it locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# Pick the torch build for your GPU (CUDA 12.8 shown) or drop --index-url for CPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[train,geo,serve,scale,export,dev]"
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
  serving/     ONNX export, quantization, ONNX Runtime engine, FastAPI service, Dask batch
               jobs, scaling benchmark
  demo.py      builds the browser demo's assets
  cli.py       `geoml` command line entry point
web/           the browser demo (static; deployed to GitHub Pages)
configs/       YAML experiment configs
deploy/        Dockerfile and Kubernetes manifests (Docker Compose is in compose.yaml)
tests/         unit, smoke and parity tests (run in CI on CPU)
docs/          architecture, results, scaling and roadmap
```

## Credits

- Interferograms: COMET LiCSAR (Lazecký et al., 2020, *Remote Sensing* 12(15), 2430),
  containing modified Copernicus Sentinel-1 data, served by
  [CEDA](https://www.ceda.ac.uk/).
- Labels and split: Hephaestus (Bountos, Papoutsis, Michail, Karavias, Elias, Parcharidis,
  *Hephaestus: A large scale multitask dataset towards InSAR understanding*, CVPR
  Workshops 2022).
- Related work:
  - Papadopoulos, Bountos, Sdraka, Karavias, Camps-Valls, Papoutsis, *Thalia: A Global,
    Multi-Modal Dataset for Volcanic Activity Monitoring*, Machine Learning: Earth (2026);
    [arXiv:2505.17782](https://arxiv.org/abs/2505.17782), first released as "Hephaestus
    Minicubes" (2025).
  - Gaddes, Hooper, Albino, *Simultaneous classification and location of volcanic
    deformation in SAR interferograms using a convolutional neural network*, Earth and Space
    Science (2024).
  - Biggs, Anantrasirichai, Albino, Lazecký, Maghsoudi, *Large-scale demonstration of
    machine learning for the detection of volcanic deformation in Sentinel-1 satellite
    imagery*, Bulletin of Volcanology (2022),
    [doi:10.1007/s00445-022-01608-x](https://doi.org/10.1007/s00445-022-01608-x); the
    [COMET Volcano Portal](https://comet.nerc.ac.uk/comet-volcano-portal/).
  - Prakash, Chitta, Geiger, *Multi-Modal Fusion Transformer for End-to-End Autonomous
    Driving* (TransFuser), CVPR 2021, [arXiv:2104.09224](https://arxiv.org/abs/2104.09224).
  - Zhang et al., *mmFormer: Multimodal Medical Transformer for Incomplete Multimodal
    Learning of Brain Tumor Segmentation*, MICCAI 2022,
    [arXiv:2206.02425](https://arxiv.org/abs/2206.02425).
  - Neverova, Wolf, Taylor, Nebout, *ModDrop: Adaptive multi-modal gesture recognition*,
    IEEE TPAMI 2016, [arXiv:1501.00102](https://arxiv.org/abs/1501.00102).
- Code: the 30 % preview rule is from the LiCSAR processor
  ([licsar_proc](https://github.com/comet-licsar/licsar_proc),
  `bin/bashlib/create_preview_wrapped`); int8 quantization follows the
  [ONNX Runtime guide](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html);
  the 2D sin-cos position embedding follows MoCo v3 / MAE, and the warmup-cosine schedule
  follows Hugging Face transformers.
- The demo uses [ONNX Runtime Web](https://onnxruntime.ai/),
  [geotiff.js](https://geotiffjs.github.io/), [Leaflet](https://leafletjs.com/),
  OpenStreetMap and OpenTopoMap.

A research project, not a warning system. For volcanic hazards, follow the local volcano
observatory.

## License

MIT, see [LICENSE](LICENSE). The data and labels keep their own licenses.
