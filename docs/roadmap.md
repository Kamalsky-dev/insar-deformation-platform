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

- [ ] Download script for Hephaestus annotations and cropped patches (Dropbox links in the
      upstream README; size to be checked before download)
- [ ] Hephaestus dataset adapter: interferogram, coherence, polygon masks, labels
- [ ] Convert to a Zarr datacube with xarray; read from local disk or S3
- [ ] Handle class imbalance (most interferograms show no deformation)
- [ ] One main training run; compare once with the numbers published in the paper

## Phase 3: serving

- [ ] ONNX export with a PyTorch/ONNX parity test
- [ ] FastAPI: `/predict`, health and readiness probes, Prometheus `/metrics`
- [ ] OGC API - Processes endpoint for area-and-dates jobs
- [ ] COG outputs, STAC items for each prediction, TiTiler for map tiles

## Phase 4: deployment and scaling

- [ ] Docker images: CPU API, worker, CUDA trainer
- [ ] `docker compose up`: API, workers, Redis, MLflow, MinIO, Prometheus, Grafana
- [ ] Helm chart and KEDA autoscaling on queue length (scale to zero)
- [ ] Local cluster with `kind`; notes for GKE/EKS/AKS
- [ ] CI builds and pushes images to GitHub Container Registry

## Phase 5: observability

- [ ] Prometheus metrics in API and workers, Grafana dashboards provisioned as code
- [ ] OpenTelemetry tracing across API, queue and worker
- [ ] Structured logs; prediction-distribution monitoring for drift

## Phase 6: custom CUDA kernel

- [ ] Phase residue op: PyTorch reference, fused CUDA kernel, CPU fallback
- [ ] `torch.library` registration, tests against the reference, benchmark in MLflow

## Machine prerequisites

- Docker Desktop (needs WSL2) for phases 4 and 5. Not installed yet.
- `kind` and `kubectl` for the Kubernetes part of phase 4.
- CUDA Toolkit matching the PyTorch build (12.8) and Visual Studio Build Tools for phase 6.
