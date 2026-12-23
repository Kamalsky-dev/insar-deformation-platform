"""`geoml` command line.

geoml train --config configs/synthetic.yaml train.epochs=3
geoml synth-preview --out preview.png --n 8
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np


def _phase_to_rgb(phase: np.ndarray) -> np.ndarray:
    """Cyclic colouring: phase -> hue, the usual way interferograms are shown."""
    from PIL import Image

    hue = ((phase + np.pi) / (2 * np.pi) * 255).astype(np.uint8)
    hsv = np.stack([hue, np.full_like(hue, 255), np.full_like(hue, 255)], axis=-1)
    return np.asarray(Image.fromarray(hsv, mode="HSV").convert("RGB"))


def cmd_synth_preview(args: argparse.Namespace) -> None:
    from PIL import Image

    from geoml.data.synthetic import SyntheticConfig, generate_sample

    rng = np.random.default_rng(args.seed)
    cfg = SyntheticConfig(size=args.size)
    rows = []
    for _ in range(args.n):
        s = generate_sample(rng, cfg)
        coh = np.repeat((s.coherence * 255).astype(np.uint8)[..., None], 3, axis=-1)
        mask = np.repeat((s.mask * 255).astype(np.uint8)[..., None], 3, axis=-1)
        rows.append(np.concatenate([_phase_to_rgb(s.phase), coh, mask], axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(args.out)
    print(f"wrote {args.out}: columns are wrapped phase, coherence, deformation mask")


def cmd_train(args: argparse.Namespace) -> None:
    from geoml.config import load_config
    from geoml.training import train

    cfg = load_config(args.config, args.overrides)
    metrics = train(cfg)
    print(json.dumps(metrics, indent=2))


HEPHAESTUS_DOWNLOADS = Path("data/hephaestus/downloads")
LICSAR_DIR = Path("data/licsar")


def cmd_download(args: argparse.Namespace) -> None:
    if args.dataset == "licsar":
        from geoml.data.licsar import fetch_licsar

        fetch_licsar(
            HEPHAESTUS_DOWNLOADS / "annotations_hephaestus.zip",
            HEPHAESTUS_DOWNLOADS / "train_test_split.json",
            args.dest or LICSAR_DIR,
            train_negatives=args.train_negatives,
            heldout_negatives=args.heldout_negatives,
            workers=args.workers,
            limit=args.limit,
        )
        return
    from geoml.data.download import download_dataset

    for path in download_dataset(args.dataset, args.parts, args.dest or HEPHAESTUS_DOWNLOADS):
        print(f"ok {path}")


def cmd_convert(args: argparse.Namespace) -> None:
    if args.dataset == "licsar":
        from geoml.data.licsar import convert_licsar

        out = args.out or LICSAR_DIR / "licsar.zarr"
        convert_licsar(args.src or LICSAR_DIR, out)
        print(f"wrote {out}")
        return
    from geoml.data.hephaestus import convert_hephaestus

    src = args.src or HEPHAESTUS_DOWNLOADS
    out = args.out or Path("data/hephaestus/hephaestus.zarr")
    convert_hephaestus(
        src / "Hephaestus_Classification.zip",
        src / "train_test_split.json",
        out,
        workers=args.workers,
        limit=args.limit,
    )
    print(f"wrote {out}")


def cmd_licsar_preview(args: argparse.Namespace) -> None:
    """Rows of preview | phase | coherence with the mask outline, to check alignment."""
    import zarr
    from PIL import Image

    from geoml.data.licsar import phase_to_rgb

    root = zarr.open_group(str(args.store), mode="r")
    labels = root["label"][:]
    rng = np.random.default_rng(args.seed)
    pool = np.flatnonzero(labels == 1) if args.positives else np.arange(labels.size)
    rows = []
    for j in np.sort(rng.choice(pool, size=min(args.n, pool.size), replace=False)):
        mask = np.asarray(root["mask"][j]) > 0
        edge = mask & ~(
            np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1)
        )
        coh = np.repeat(np.asarray(root["coherence"][j])[..., None], 3, axis=-1)
        tiles = [
            np.asarray(root["insar"][j]).copy(),
            phase_to_rgb(np.asarray(root["phase"][j], dtype=np.float32)),
            coh,
        ]
        for t in tiles:
            t[edge] = 255
        rows.append(np.concatenate(tiles, axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(args.out)
    print(f"wrote {args.out}: columns are LiCSAR preview, wrapped phase, coherence")


def cmd_export(args: argparse.Namespace) -> None:
    from geoml.serving.export import export_onnx

    out = export_onnx(args.checkpoint, args.out)
    print(f"wrote {out / 'model.onnx'} and {out / 'model.json'}")


def cmd_quantize(args: argparse.Namespace) -> None:
    from geoml.serving.quantize import quantize_and_report

    report = quantize_and_report(args.model, args.store, args.out, split=args.split)
    print(f"{report['windows']} {report['split']} windows, threshold {report['threshold']:.3f}")
    cols = (
        "size_mb",
        "seconds_per_tile_1_thread",
        "f1",
        "auroc",
        "auprc",
        "seg_iou",
        "max_abs_prob_diff_vs_fp32",
        "decisions_changed_vs_fp32",
    )
    print("variant".ljust(14) + "".join(c[:12].rjust(14) for c in cols))
    for name, v in report["variants"].items():
        print(name.ljust(14) + "".join(f"{v[c]:>14.4g}" for c in cols))


def cmd_demo(args: argparse.Namespace) -> None:
    from geoml.demo import build_demo

    build_demo(args.model, args.store, LICSAR_DIR / "manifest.json", args.report, args.web)
    print(f"demo assets written to {args.web}")


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from geoml.serving.app import create_app

    app = create_app(args.model, args.threads, args.concurrency, args.max_queue)
    uvicorn.run(app, host=args.host, port=args.port)


def cmd_batch(args: argparse.Namespace) -> None:
    from geoml.serving.batch import connect, load_scenes, run_batch, to_csv

    scenes = load_scenes(args.scenes)
    model, out = str(args.model), args.out
    if not args.scheduler:  # local workers see this machine's paths
        model = str(args.model.resolve())
        out = str(Path(out).resolve()) if out and "://" not in out else out
    count = 0

    def report(r: dict) -> None:
        nonlocal count
        count += 1
        detail = r.get("error") or f"P = {r['probability']:.3f}" + " DETECTED" * r["detected"]
        logging.info("%d: %s %s %s", count, r["id"], r["status"], detail)

    workers = args.min_workers or args.workers
    with connect(args.scheduler, workers, args.max_workers) as client:
        records = run_batch(client, scenes, model, out, args.threads, report)
    table = to_csv(records)
    if out:
        import fsspec

        with fsspec.open(f"{out}/results.csv", "w", encoding="utf-8", newline="") as f:
            f.write(table)
        print(f"wrote {out}/results.csv")
    else:
        print(table, end="")
    bad = [r["id"] for r in records if r["status"] != "ok"]
    if bad:
        raise SystemExit(f"{len(bad)} of {len(records)} scenes not scored: {', '.join(bad[:5])}")


def cmd_bench(args: argparse.Namespace) -> None:
    from geoml.serving.bench import run_benchmarks

    report = run_benchmarks(
        args.what, args.model, args.steps, args.scenes, args.requests, args.repeats
    )
    report_path = args.out
    if report_path.exists():
        report = json.loads(report_path.read_text()) | report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {report_path}")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(prog="geoml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train a model from a YAML config")
    p_train.add_argument("--config", type=Path, default=None)
    p_train.add_argument("overrides", nargs="*", help="dotted overrides, e.g. train.epochs=3")
    p_train.set_defaults(func=cmd_train)

    p_prev = sub.add_parser("synth-preview", help="render synthetic interferograms to a PNG")
    p_prev.add_argument("--out", type=Path, default=Path("synthetic_preview.png"))
    p_prev.add_argument("--n", type=int, default=6)
    p_prev.add_argument("--size", type=int, default=224)
    p_prev.add_argument("--seed", type=int, default=0)
    p_prev.set_defaults(func=cmd_synth_preview)

    p_dl = sub.add_parser("download", help="download a public dataset (resumable)")
    p_dl.add_argument("dataset", choices=["hephaestus", "licsar"])
    p_dl.add_argument("--parts", nargs="+", default=["annotations", "split", "patches"])
    p_dl.add_argument("--dest", type=Path, default=None)
    p_dl.add_argument("--train-negatives", type=int, default=2500, help="licsar only")
    p_dl.add_argument("--heldout-negatives", type=int, default=1500, help="licsar only")
    p_dl.add_argument("--workers", type=int, default=16, help="licsar only: parallel reads")
    p_dl.add_argument("--limit", type=int, default=None, help="licsar only: fetch the first N")
    p_dl.set_defaults(func=cmd_download)

    p_conv = sub.add_parser("convert", help="convert downloaded data to a Zarr datacube")
    p_conv.add_argument("dataset", choices=["hephaestus", "licsar"])
    p_conv.add_argument("--src", type=Path, default=None)
    p_conv.add_argument("--out", type=Path, default=None)
    p_conv.add_argument("--workers", type=int, default=8)
    p_conv.add_argument("--limit", type=int, default=None, help="convert only the first N")
    p_conv.set_defaults(func=cmd_convert)

    p_lp = sub.add_parser("licsar-preview", help="render LiCSAR windows with their masks")
    p_lp.add_argument("--store", type=Path, default=LICSAR_DIR / "licsar.zarr")
    p_lp.add_argument("--out", type=Path, default=Path("licsar_preview.png"))
    p_lp.add_argument("--n", type=int, default=6)
    p_lp.add_argument("--seed", type=int, default=0)
    p_lp.add_argument("--positives", action="store_true", help="only windows with deformation")
    p_lp.set_defaults(func=cmd_licsar_preview)

    p_exp = sub.add_parser("export", help="export a checkpoint to ONNX with a model card")
    p_exp.add_argument("--checkpoint", type=Path, default=Path("artifacts/best.pt"))
    p_exp.add_argument("--out", type=Path, default=Path("models/insar-licsar"))
    p_exp.set_defaults(func=cmd_export)

    p_q = sub.add_parser("quantize", help="fp16 and int8 variants, compared on the test set")
    p_q.add_argument("--model", type=Path, default=Path("models/insar-licsar"))
    p_q.add_argument("--store", type=Path, default=LICSAR_DIR / "licsar.zarr")
    p_q.add_argument("--out", type=Path, default=Path("models"))
    p_q.add_argument("--split", default="test", choices=["val", "test"])
    p_q.set_defaults(func=cmd_quantize)

    p_demo = sub.add_parser("demo", help="build the browser demo's model, gallery and data")
    p_demo.add_argument("--model", type=Path, default=Path("models/insar-licsar-int8"))
    p_demo.add_argument("--store", type=Path, default=LICSAR_DIR / "licsar.zarr")
    p_demo.add_argument("--report", type=Path, default=Path("models/quantization.json"))
    p_demo.add_argument("--web", type=Path, default=Path("web"))
    p_demo.set_defaults(func=cmd_demo)

    p_srv = sub.add_parser("serve", help="run the prediction API")
    p_srv.add_argument("--model", type=Path, default=Path("models/insar-licsar"))
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--threads", type=int, default=None, help="ONNX Runtime threads")
    p_srv.add_argument("--concurrency", type=int, default=1, help="rasters scored at a time")
    p_srv.add_argument("--max-queue", type=int, default=32, help="then answer 503")
    p_srv.set_defaults(func=cmd_serve)

    p_b = sub.add_parser("batch", help="score many interferograms in parallel with Dask")
    p_b.add_argument(
        "scenes", help="CSV with frame,primary,secondary or phase,coherence; or synthetic:N"
    )
    p_b.add_argument("--model", type=Path, default=Path("web/model"))
    p_b.add_argument("--out", default=None, help="folder or s3:// URL for maps and records")
    p_b.add_argument(
        "--scheduler",
        default=os.environ.get("DASK_SCHEDULER_ADDRESS"),
        help="address of a Dask cluster, e.g. tcp://scheduler:8786; default: this machine",
    )
    p_b.add_argument("--workers", type=int, default=2, help="local worker processes")
    p_b.add_argument("--min-workers", type=int, default=None, help="with --max-workers")
    p_b.add_argument("--max-workers", type=int, default=None, help="add workers under load")
    p_b.add_argument("--threads", type=int, default=1, help="ONNX Runtime threads per worker")
    p_b.set_defaults(func=cmd_batch)

    p_bench = sub.add_parser("bench", help="measure how batch jobs and the API scale")
    p_bench.add_argument("what", nargs="+", choices=["batch", "autoscale", "api"])
    p_bench.add_argument("--model", type=Path, default=Path("web/model"))
    p_bench.add_argument("--steps", type=int, nargs="+", default=[1, 2, 4, 6])
    p_bench.add_argument("--scenes", type=int, default=36, help="frames per batch run")
    p_bench.add_argument("--requests", type=int, default=240, help="requests per API run")
    p_bench.add_argument("--repeats", type=int, default=3, help="report the median run")
    p_bench.add_argument("--out", type=Path, default=Path("docs/scaling.json"))
    p_bench.set_defaults(func=cmd_bench)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
