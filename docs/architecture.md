# Architecture

The platform has three parts: **training** (offline, on a GPU), **serving** (online, scales
out on CPUs or GPUs), and **observability** (always on). They share one Python package,
`geoml`, and one model contract: a dict of named modalities in, classification and
segmentation logits out.

```
                 +--------------------- training (GPU workstation / cloud GPU) ----+
  Hephaestus --> | Zarr datacube --> DataLoader --> MultiBranchFusionNet --> MLflow  |
  synthetic  --> |                                                  (runs, metrics, |
                 |                                                   model registry)|
                 +-------------------------------------------------------+---------+
                                                                         | export ONNX
                 +----------------------- serving (Docker / Kubernetes) -v---------+
  client ------> | FastAPI gateway --> job queue --> N inference workers (ONNX RT)  |
  (STAC / OGC)   |      |                                  |                       |
                 |      +-- STAC catalogue of results <----+-- COG outputs in S3    |
                 +------------------------------------------------------------------+
                 +------------- observability: Prometheus + Grafana + OpenTelemetry +
```

## Model: multi-branch fusion network

See [src/geoml/models/fusion.py](../src/geoml/models/fusion.py).

| Stage | What it does | Why |
|---|---|---|
| Input encoding | Wrapped phase becomes (sin, cos) | Phase is an angle; -pi and +pi are the same value |
| Per-modality encoders | One encoder per input (phase, coherence, later DEM): the small residual CNN trained from scratch, or any timm backbone with features at strides 4 to 32, optionally pretrained (`model.encoder`, `model.pretrained`) | Inputs have very different statistics; pretrained weights help when labelled positives are scarce |
| Fusion, strides 4 and 8 | Concatenate and mix with a 1x1 conv | Cheap at high resolution; feeds the decoder skips |
| Fusion, strides 16 and 32 | Joint self-attention over tokens of all modalities, shared 2D position embedding, per-pixel gate | Lets phase evidence attend to coherence anywhere in the scene |
| Modality dropout | Optional inputs dropped per sample in training, replaced by a learned token and masked from attention | The deployed model runs with any subset of optional inputs |
| Heads | Attention-pooled classifier plus FPN segmentation decoder | Hephaestus has both labels; multitask learning uses both |

Size: 5.7M parameters at the default widths, 15.4M with a ResNet-18 encoder (the pretrained encoder trains at a tenth of the learning rate of the new layers, `train.backbone_lr_scale`). A batch of 32 images at 224x224 trains in
bf16 well inside the 8 GB of an RTX 4060 Laptop GPU.

**One run, no comparison grid.** The only ablation is free: after training, the best
weights are evaluated again with each optional modality removed (`best_without_coherence/*`
in MLflow). Modality dropout makes this a fair test without retraining.

## Data: where xarray, Zarr and COG fit

| Format | Used for | Why |
|---|---|---|
| **Zarr** (via xarray) | Training set as one chunked datacube: `sample x y x x`, variables `phase`, `coherence`, `mask`, with frame and dates as coordinates | ~20k small PNGs become one store that streams from local disk or S3 with no unpacking. Cloud-native: workers read only the chunks they need |
| **xarray** | Per-volcano time stacks of LiCSAR interferograms (`time x y x x`) for inference | Labelled dims and CRS-aware ops through rioxarray |
| **GeoTIFF over HTTP** (rasterio `/vsicurl/`) | Training windows read straight from LiCSAR's archive | Only the rows of each window are transferred: about 30 GB instead of 330 GB for full files |
| **Cloud-Optimized GeoTIFF** | Every prediction (deformation probability map) | The standard raster output: HTTP range reads, any GIS opens it, TiTiler serves map tiles straight from it |
| **STAC** | Catalogue of inputs and predictions | The standard way to search EO data by place, time and properties. Clients like pystac-client, QGIS and STAC Browser work with it out of the box |

Zarr is not used for single predictions: one map is one COG.

## Serving and scaling

- **API:** FastAPI. Two styles of endpoint:
  - `POST /predict`: send an interferogram, get the mask back. Synchronous, for small inputs.
  - **OGC API - Processes** (`/processes/detect-deformation/execution`): submit an area and
    dates, get a job id, poll, and receive a STAC item that points to the COG. This is the
    OGC standard for "run a model on EO data as a service".
- **Inference:** ONNX Runtime in the workers, so serving images need no PyTorch and can
  run on plain CPUs. A test checks that the ONNX and PyTorch outputs match.
- **Browser demo, no server:** the int8 model (26 MB) is published with a static page on
  GitHub Pages. A Web Worker fetches LiCSAR GeoTIFFs straight from CEDA (it sends CORS
  headers), decodes them with geotiff.js, and runs the same multilook, tiling and feathered
  stitching as the Python engine before ONNX Runtime Web (WebAssembly) scores each tile.
  Hosting costs nothing because the visitor's CPU does the work.
- **Scaling, one machine:** `docker compose up --scale worker=N`. Workers pull jobs from a
  Redis queue, so adding workers adds throughput.
- **Scaling, a cluster:** the same images, deployed with a Helm chart. **KEDA** scales
  workers on queue length, down to zero when idle, so an always-available demo costs
  nothing while nobody uses it. Locally this runs on `kind` (Kubernetes in Docker), and in
  the cloud on any managed Kubernetes (GKE, EKS, AKS).
- **One-click deploy:** `docker compose up` brings up the whole stack (API, workers, Redis,
  MLflow, MinIO as S3, Prometheus, Grafana) with a pre-trained model.

## Observability

MLflow covers the **ML side**: experiments, parameters, metrics, artifacts, the model
registry, and system metrics during training (CPU, RAM, GPU utilisation and memory). It is
not built to watch a live service, so the **system side** uses the standard stack:

| Signal | Tool | Examples |
|---|---|---|
| Metrics | Prometheus, Grafana | Request rate, p50/p95/p99 latency, inference time, queue depth, worker count, error rate |
| Traces | OpenTelemetry to Jaeger or Tempo | One request followed through the API, queue, worker and S3 write |
| Logs | Structured JSON logs to Loki | Correlated with traces through the trace id |
| Model health | Prometheus histograms of predicted probability | Shows drift when the input data changes |

Grafana dashboards ship as provisioned JSON, so `docker compose up` starts with them ready.

## Custom CUDA kernel

An InSAR-specific op rather than a toy: **phase residue detection**. A residue is a 2x2
pixel loop whose wrapped phase differences do not sum to zero. Residues mark noise and
places where phase unwrapping breaks, so they are a useful extra input channel and a
quality metric. The plan:

1. A reference implementation in PyTorch (the ground truth for tests).
2. A CUDA kernel in C++ that fuses residue computation with the (sin, cos) encoding in
   one pass over memory, built with `torch.utils.cpp_extension`.
3. Registered as a `torch.library` custom op with a CPU fallback, so it works with
   `torch.compile` and on machines without CUDA.
4. A benchmark against the PyTorch version, with results logged to MLflow.
