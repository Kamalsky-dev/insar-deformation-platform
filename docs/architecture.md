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
  geoml batch -> | Dask scheduler --> 1..N workers (ONNX Runtime) --> COGs + records|
  client ------> | Service -------> 1..N FastAPI replicas (ONNX Runtime) --> JSON   |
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

How it is run, scaled, measured and tested is in [scaling.md](scaling.md). The design:

- **One image** for the API, the Dask scheduler, the workers and batch jobs. It has ONNX
  Runtime and no PyTorch; a test imports the serving code with PyTorch blocked, and another
  checks that the ONNX and PyTorch outputs match.
- **API:** FastAPI, for one interferogram at a time. `POST /predict` returns the verdict,
  `POST /predict/map` the probability map. Stateless, so replicas can be added freely; a
  replica with a full queue answers 503 instead of running out of memory.
- **Batch jobs:** Dask, for many interferograms. One scene is one task, tasks are independent
  and safe to repeat, and the output folder records what is done.
- **Why Dask** and not a message queue with custom workers: it runs unchanged on a laptop and
  on a cluster, retries the work of lost workers, has a dashboard, and is what the Earth
  observation community already uses with xarray and Zarr.
- **Autoscaling on CPU**, with the autoscaler built into Kubernetes. Scoring is pure CPU work,
  so CPU load says whether scenes are waiting, and no extra operator has to be installed.
- **Browser demo, no server:** the int8 model (26 MB) is published with a static page on
  GitHub Pages. A Web Worker fetches LiCSAR GeoTIFFs straight from CEDA (it sends CORS
  headers), decodes them with geotiff.js, and runs the same multilook, tiling and feathered
  stitching as the Python engine before ONNX Runtime Web (WebAssembly) scores each tile.
  Hosting costs nothing because the visitor's CPU does the work.

Planned: an **OGC API - Processes** endpoint (submit an area and dates, get a STAC item that
points to the COG), the OGC standard for "run a model on EO data as a service".

## Observability

MLflow covers the **ML side**: experiments, parameters, metrics, artifacts, the model
registry, and system metrics during training (CPU, RAM, GPU utilisation and memory). It is
not built to watch a live service, so the **system side** uses the standard stack. Built so
far: Prometheus metrics from the API (requests, latency, queue depth, score distribution) and
from Dask. Dashboards, traces and log collection are planned:

| Signal | Tool | Examples |
|---|---|---|
| Metrics | Prometheus, Grafana | Request rate, p50/p95/p99 latency, inference time, queue depth, worker count, error rate |
| Traces | OpenTelemetry to Jaeger or Tempo | One request followed through the API, queue, worker and S3 write |
| Logs | Structured JSON logs to Loki | Correlated with traces through the trace id |
| Model health | Prometheus histograms of predicted probability | Shows drift when the input data changes |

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
