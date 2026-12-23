# Roadmap

Each phase ends in something that runs and is committed. The order puts the riskiest
part (real data) first, so serving and scaling are built around a model that works.

## Phase 1: foundation (done)

- [x] Package layout, typed YAML config with command-line overrides
- [x] Physics-based synthetic interferograms (Mogi source, turbulent atmosphere, ramp, decorrelation)
- [x] Phase-aware augmentations: (sin, cos) encoding, constant offset, conjugation
- [x] Multi-branch fusion network with cross-modal attention and modality dropout
- [x] Training loop: bf16, cosine schedule, multitask loss, F1/AUROC/IoU
- [x] MLflow: params, metrics, system and GPU metrics, checkpoints, model registry
- [x] Tests (90 % coverage) and GitHub Actions CI on CPU

## Phase 2: real data

- [x] `geoml download hephaestus`: annotations (11.7 MB), split (3.4 MB), cropped patches
      (11.9 GB), resumable. The 100 GB raw archive is listed but not fetched by default.
- [x] `geoml convert hephaestus`: archive read in place, one sharded Zarr v3 datacube
- [x] Class imbalance: balanced sampling, AUPRC for model selection, threshold tuned on val
- [x] One main training run; compare once with the numbers published in the paper
      (see [results.md](results.md)): test F1 0.62, AUROC 0.95, from scratch in 10 minutes
- [x] Pretrained backbone as the one targeted change: any timm encoder via `model.encoder`,
      run with ImageNet ResNet-18 (the paper's baseline). Test AUROC 0.948 -> 0.976,
      AUPRC 0.623 -> 0.668, seg IoU 0.262 -> 0.281; F1 unchanged (0.61) because the model
      overfits the 1,614 positives and the val-tuned threshold transfers poorly
      ([results.md](results.md)). SSL4EO weights were left out: they come from Sentinel-2
      optical or Sentinel-1 backscatter, no closer to rendered wrapped phase than ImageNet

What the data turned out to be: the cropped patches are RGB renderings of wrapped phase
(LiCSAR palette, 8 levels per colour channel, white for no data) and come **without
coherence**. Turning the colours back into phase is lossy and fails on patches that overlay
amplitude, so the model takes the RGB image as a 3-channel input, as the paper's baselines do.

## Phase 2b: true phase and coherence from LiCSAR (done)

- [x] Polygons drawn on LiCSAR previews map onto the GeoTIFF grid (the preview is the
      GeoTIFF at 30 %); checked by eye on positives from several frames
- [x] `geoml download licsar`: windowed HTTP reads of wrapped phase, coherence and the
      preview for all positives and 4,000 sampled negatives; resumable, parallel reads
- [x] `geoml convert licsar`: one Zarr cube of georeferenced 384 x 384 windows (about 200 m)
      with phase, coherence, RGB preview and mask; `geoml licsar-preview` to check alignment
- [x] Split by frame as the public split, val and test by whole interferogram
- [x] One comparison, input only: RGB preview vs phase + coherence. Detection is a tie (test
      AUPRC 0.843 vs 0.838); coherence adds little ([results.md](results.md))

Not done: a DEM input, per-frame `time x y x x` stacks with rioxarray (natural with serving),
and self-supervised pretraining on unlabelled LiCSAR interferograms, which the same fetch
code can now supply.

## Phase 3: serving (in progress)

- [x] ONNX export with a PyTorch/ONNX parity test (`geoml export`): dynamic batch and size,
      a model card with preprocessing stats and the val-tuned threshold; parity 6e-6 on
      the LiCSAR phase + coherence model
- [x] ONNX Runtime engine: same preprocessing as training (tested against the dataset),
      multilooking, overlapping tiles with feathered blending, so a whole frame works
- [x] FastAPI (`geoml serve`): `/predict` (JSON verdict and tile scores), `/predict/map`
      (Cloud-Optimized GeoTIFF of P(deformation)), `/healthz`, `/readyz`, `/model`,
      Prometheus `/metrics`. A full LiCSAR frame (2,553 x 2,796 pixels) takes about 2 s on CPU
- [x] Quantization (`geoml quantize`): fp16 weights (52 MB) and static int8 QDQ with
      per-channel weights (26 MB, 2x faster on one CPU thread), scored on the test windows:
      no measurable loss, 6 of 898 decisions change
- [x] Browser demo on GitHub Pages (`web/`, built by `geoml demo`): ONNX Runtime Web runs the
      int8 model in a worker on LiCSAR GeoTIFFs fetched from CEDA, about 12 s per frame; the
      JavaScript preprocessing is tested against the Python in CI
- [ ] OGC API - Processes endpoint for frame-and-dates jobs (fetch from LiCSAR, run, store)
- [ ] STAC items for each prediction, TiTiler for map tiles

## Phase 4: deployment and scaling (done)

- [x] `geoml batch`: many interferograms on Dask, on one machine or a cluster; resumable, and
      the scenes of a lost worker are redone
- [x] `geoml bench`: throughput against workers, API latency against replicas, and workers
      following the load ([scaling.md](scaling.md))
- [x] One CPU image without PyTorch; `docker compose up --scale worker=N`
- [x] Kubernetes manifests with autoscaling for the API and the Dask workers
- [x] GitHub Actions builds the image, runs it with Compose and on a `kind` cluster of
      three simulated machines, checks that workers and API replicas are added and removed and
      that a batch job survives the loss of a machine, and publishes the image

Left out: a Redis queue and KEDA (Dask's scheduler is the queue, and Kubernetes' own
autoscaler is enough), and a training image (training is a single-GPU job).

## Phase 5: observability

- [x] Prometheus metrics in the API; Dask has its own
- [ ] Grafana dashboards provisioned as code
- [ ] OpenTelemetry tracing across API, queue and worker
- [ ] Structured logs; prediction-distribution monitoring for drift

## Phase 6: custom CUDA kernel

- [ ] Phase residue op: PyTorch reference, fused CUDA kernel, CPU fallback
- [ ] `torch.library` registration, tests against the reference, benchmark in MLflow

## Machine prerequisites

- Docker is only needed to build the image locally; GitHub Actions builds and tests it.
- CUDA Toolkit matching the PyTorch build (12.8) and Visual Studio Build Tools for phase 6.
