# Scaling and deployment

The same code scores one interferogram on a laptop and thousands on a cluster. There are two
ways in, and both grow by adding identical one-CPU workers:

- **Batch jobs** run on [Dask](https://distributed.dask.org/): `geoml batch` turns a list of
  interferograms into tasks, and any number of workers, on one or many machines, take them
  from a shared queue.
- **The API** (FastAPI) keeps no state, so it scales by adding replicas behind a load
  balancer.

```
                      +--------------- Kubernetes (deploy/k8s) ----------------+
 geoml batch -------> | Dask scheduler --> worker, worker, ... 1 to 20         | --> maps (COG)
 (scene list)         |                      ^ autoscaler: CPU above 60 %      |     + records,
                      |                                                        |     folder or S3
 POST /predict -----> | Service ---------> API replica, ...    1 to 10         | --> JSON or COG
                      |                      ^ autoscaler: CPU above 60 %      |
                      +--------------------------------------------------------+
                        pods that no longer fit --> the cloud adds machines
```

## Measured on one laptop

`geoml bench batch autoscale api` on a 6-core laptop (AMD Ryzen 5 7640HS, Windows 11), int8
model, one CPU thread per worker, median of 3 runs. Raw numbers:
[scaling.json](scaling.json).

![Batch throughput against workers, API response time against replicas, and workers over time](../web/img/scaling.svg)

**Batch jobs**, full frames of 2,553 x 2,796 pixels:

| Workers | Frames per hour | Speedup | Time per frame, one worker | Workers busy |
|---|---|---|---|---|
| 1 | 1,337 | 1.0x | 2.7 s | 100 % |
| 2 | 2,537 | 1.9x | 2.8 s | 100 % |
| 4 | 4,472 | 3.3x | 3.2 s | 100 % |
| 6 | 5,708 | 4.3x | 3.8 s | 99 % |

Workers are busy 99 % of the time, so handing out the work costs about 1 %. The speedup stays
below the number of workers because the laptop's cores share power and memory: a frame takes
2.7 s on a worker that is alone and 3.8 s next to five others. Workers on separate
machines do not slow each other down that way, but that was not measured. A worker needs
about 770 MB of memory.

**The API**, 12 clients sending windows of 768 x 768 pixels without pause:

| Replicas | Requests per second | Speedup | Median response | 95th percentile |
|---|---|---|---|---|
| 1 | 5.1 | 1.0x | 2.21 s | 2.96 s |
| 2 | 9.4 | 1.8x | 1.36 s | 1.46 s |
| 4 | 19.9 | 3.9x | 0.60 s | 0.68 s |
| 6 | 24.6 | 4.8x | 0.48 s | 0.64 s |

No request failed. The load generator runs on the same laptop and uses some of its CPU.

**Autoscaling:** a pool that starts with 1 worker gets 72 frames at once. It has 6 workers
within 2 seconds, finishes in 42 seconds, and is back to 1 worker 2 seconds later. These
are processes on one machine. On Kubernetes the same steps take minutes, because the load is
measured first and new machines have to start.

The frames are synthetic and on the local disk, so this measures the software and the CPU,
not the download. As a check on real data, the 12 frames in `deploy/scenes.csv`, read from
CEDA over a home connection, took 40 seconds including start-up.

## Run it

### On one computer

```powershell
pip install -e ".[serve,scale]"
geoml batch synthetic:24 --workers 4                                    # no data needed
geoml batch deploy/scenes.csv --out results --workers 4                 # real LiCSAR frames
geoml batch deploy/scenes.csv --out results --min-workers 1 --max-workers 6   # grow with load
```

`deploy/scenes.csv` lists 12 interferograms from the held-out test frames, read straight from
the CEDA archive. Every scene gives a Cloud-Optimized GeoTIFF of P(deformation) and a JSON
record, and the run ends with `results.csv`. Stop it and start it again, and it skips the
scenes that are done.

### With Docker

```powershell
docker compose up --build --scale worker=4     # API on :8000, Dask dashboard on :8787
docker compose run --rm batch                  # 24 frames on the 4 workers
```

### On a cloud cluster

`deploy/k8s` is plain Kubernetes, with nothing tied to one provider. On Google Cloud, where
GKE Autopilot adds and removes machines by itself, the whole deployment is:

```powershell
gcloud container clusters create-auto geoml --region europe-north1
kubectl apply -k deploy/k8s
kubectl create -f deploy/k8s/job.yaml          # 200 frames; watch the workers arrive with
kubectl -n geoml get hpa,pods --watch
```

`gcloud container clusters delete geoml --region europe-north1` ends it, and the bill. On AWS
and Azure only the first command differs: EKS Auto Mode, or AKS with
`--enable-cluster-autoscaler`. EKS also needs the metrics-server add-on.

The limits that decide the cost are `maxReplicas` in [batch.yaml](../deploy/k8s/batch.yaml)
(20 workers) and [api.yaml](../deploy/k8s/api.yaml) (10 replicas), at one CPU each.

For real data, put the scene list in a ConfigMap and send the results to a bucket; the
commands are at the top of [job.yaml](../deploy/k8s/job.yaml).

## How it copes with load and failure

- **More load:** a worker is near 100 % CPU while scenes are waiting. Above 60 % on average
  the autoscaler adds workers, at most doubling every 15 seconds. New workers join the
  running job at once, because waiting scenes stay in the scheduler's queue and are not
  assigned in advance.
- **Less load:** after two quiet minutes the workers are removed again, down to one.
- **A machine disappears:** its scenes go to other workers, after 30 seconds if it just goes
  silent, and at once if only the worker's process dies. Scenes share nothing and writing
  one twice gives the same files, so this is safe, and cheap spot machines can be used.
- **A bad file** is reported in `results.csv` and does not stop the run. Failed reads are
  tried three times.
- **Too many API requests:** a replica works on one raster at a time and queues 32 more. After
  that it answers `503` with `Retry-After`, so it never runs out of memory.

## What is tested, and where

| What | Where |
|---|---|
| Batch results equal a single-process run; resume; bad files; a worker killed mid-run; API load shedding | `tests/test_batch.py`, on every push |
| Throughput against the number of workers, and local autoscaling | `geoml bench`, the numbers above |
| The Docker image, and Compose with 3 workers | [deploy.yml](../.github/workflows/deploy.yml) in GitHub Actions |
| The Kubernetes files: workers and API replicas are added under load and removed afterwards, with no lost API request | The same workflow, on a [kind](https://kind.sigs.k8s.io/) cluster of three simulated machines |
| A machine is cut off from the network during a batch job, and every frame is still scored | The same |
| **Not tested:** a real cloud cluster, where machines are added and have their own CPUs, network and storage | No cloud account is used for this project |

## Limits

- Kubernetes waits about five minutes before it replaces the pods of a lost machine. The other
  workers go on meanwhile, but if the scheduler was on that machine, the job waits for it.
- There is one Dask scheduler. If it restarts, the job starts again; with `--out` it skips
  the finished scenes.
- The API has no login, so the Kubernetes Service is only reachable inside the cluster. Put an
  ingress with authentication in front before making it public.
- Whoever can reach a Dask scheduler can run code on it. The network policy in `batch.yaml`
  only lets this application's own pods connect.
- Serving runs on CPUs: the int8 model is made for them, and one-CPU workers are easy to add in
  numbers. The fp32 model could run on GPUs, but the engine only asks ONNX Runtime for its CPU
  backend today, and GPU speed has not been measured.
- Training uses one GPU. Only inference is distributed.
