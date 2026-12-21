"""`geoml` command line.

geoml train --config configs/synthetic.yaml train.epochs=3
geoml synth-preview --out preview.png --n 8
"""

from __future__ import annotations

import argparse
import json
import logging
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


def cmd_download(args: argparse.Namespace) -> None:
    from geoml.data.download import download_dataset

    for path in download_dataset(args.dataset, args.parts, args.dest):
        print(f"ok {path}")


def cmd_convert(args: argparse.Namespace) -> None:
    from geoml.data.hephaestus import convert_hephaestus

    src = args.src
    convert_hephaestus(
        src / "Hephaestus_Classification.zip",
        src / "train_test_split.json",
        args.out,
        workers=args.workers,
        limit=args.limit,
    )
    print(f"wrote {args.out}")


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
    p_dl.add_argument("dataset", choices=["hephaestus"])
    p_dl.add_argument("--parts", nargs="+", default=["annotations", "split", "patches"])
    p_dl.add_argument("--dest", type=Path, default=Path("data/hephaestus/downloads"))
    p_dl.set_defaults(func=cmd_download)

    p_conv = sub.add_parser("convert", help="convert the Hephaestus patch archive to Zarr")
    p_conv.add_argument("dataset", choices=["hephaestus"])
    p_conv.add_argument("--src", type=Path, default=Path("data/hephaestus/downloads"))
    p_conv.add_argument("--out", type=Path, default=Path("data/hephaestus/hephaestus.zarr"))
    p_conv.add_argument("--workers", type=int, default=8)
    p_conv.add_argument("--limit", type=int, default=None, help="convert only the first N")
    p_conv.set_defaults(func=cmd_convert)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
