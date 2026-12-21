"""Training loop: bf16 autocast, cosine schedule with warmup, MLflow tracking.

Kept deliberately plain (no Lightning) so every step is visible and easy to profile.
"""

from __future__ import annotations

import logging
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from geoml.config import ExperimentConfig
from geoml.data import build_dataset
from geoml.models import build_model, count_parameters
from geoml.training.losses import MultiTaskLoss
from geoml.training.metrics import MetricAccumulator
from geoml.training.tracking import Tracker

log = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, dict):
            out[k] = {kk: vv.to(device, non_blocking=True) for kk, vv in v.items()}
        else:
            out[k] = v.to(device, non_blocking=True)
    return out


def cosine_with_warmup(total_steps: int, warmup_steps: int):
    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return fn


@torch.no_grad()
def evaluate(
    model, loader, loss_fn, device, amp_dtype, drop: tuple[str, ...] = ()
) -> dict[str, float]:
    """Evaluate, optionally with some modalities removed from the inputs."""
    model.eval()
    acc = MetricAccumulator()
    losses = []
    for batch in loader:
        batch = to_device(batch, device)
        inputs = {k: v for k, v in batch["inputs"].items() if k not in drop}
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            outputs = model(inputs)
        losses.append(float(loss_fn(outputs, batch)["loss"]))
        acc.update(outputs, batch)
    metrics = acc.compute()
    metrics["loss"] = float(np.mean(losses)) if losses else float("nan")
    return metrics


def train(cfg: ExperimentConfig) -> dict[str, float]:
    seed_everything(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    amp_dtype = torch.bfloat16 if (cfg.train.amp and device.type == "cuda") else None

    train_ds = build_dataset(cfg.data, "train")
    val_ds = build_dataset(cfg.data, "val")
    loader_kw = {
        "batch_size": cfg.train.batch_size,
        "num_workers": cfg.train.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": cfg.train.num_workers > 0,
    }
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    model = build_model(cfg.model).to(device)
    loss_fn = MultiTaskLoss(cfg.loss, cfg.model.num_classes).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
    )
    total_steps = cfg.train.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, cosine_with_warmup(total_steps, int(cfg.train.warmup_fraction * total_steps))
    )

    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    tracker = Tracker(cfg.tracking)
    tags = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "n_parameters": str(count_parameters(model)),
        "torch_version": torch.__version__,
    }
    optional = [m.name for m in cfg.model.modalities if not m.required]

    best_f1, step = -1.0, 0
    final: dict[str, float] = {}
    with tracker.start_run(cfg, tags):
        log.info(
            "training %s params on %s for %d steps",
            tags["n_parameters"],
            tags["device"],
            total_steps,
        )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(cfg.train.epochs):
            model.train()
            t0, n_seen = time.perf_counter(), 0
            for batch in train_loader:
                batch = to_device(batch, device)
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    outputs = model(batch["inputs"])
                losses = loss_fn(outputs, batch)
                optimizer.zero_grad(set_to_none=True)
                losses["loss"].backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
                optimizer.step()
                scheduler.step()
                step += 1
                n_seen += batch["label"].shape[0]
                if step % cfg.train.log_every_n_steps == 0:
                    tracker.log_metrics(
                        {
                            "train/loss": float(losses["loss"]),
                            "train/loss_cls": float(losses["loss_cls"]),
                            "train/loss_seg": float(losses["loss_seg"]),
                            "train/grad_norm": float(grad_norm),
                            "train/lr": scheduler.get_last_lr()[0],
                        },
                        step,
                    )
            elapsed = time.perf_counter() - t0
            perf = {
                "perf/train_samples_per_s": n_seen / max(elapsed, 1e-9),
                "perf/epoch_s": elapsed,
            }
            if device.type == "cuda":
                perf["perf/peak_gpu_mem_mb"] = torch.cuda.max_memory_allocated(device) / 2**20

            val = evaluate(model, val_loader, loss_fn, device, amp_dtype)
            tracker.log_metrics({f"val/{k}": v for k, v in val.items()} | perf, step)
            log.info("epoch %d  val %s", epoch, {k: round(v, 4) for k, v in val.items()})

            if val["f1"] > best_f1:
                best_f1 = val["f1"]
                torch.save(
                    {"model": model.state_dict(), "config": cfg.model_dump(mode="json")}, best_path
                )
            final = val

        # Reload the best weights, then measure how the model copes without each optional input.
        # This is the "ablation" for free: same weights, no retraining.
        model.load_state_dict(
            torch.load(best_path, map_location=device, weights_only=True)["model"]
        )
        best = evaluate(model, val_loader, loss_fn, device, amp_dtype)
        tracker.log_metrics({f"best/{k}": v for k, v in best.items()}, step)
        for name in optional:
            ablated = evaluate(model, val_loader, loss_fn, device, amp_dtype, drop=(name,))
            tracker.log_metrics({f"best_without_{name}/{k}": v for k, v in ablated.items()}, step)
        tracker.log_artifact(best_path, "checkpoints")
        if cfg.tracking.register_model_as:
            tracker.log_model(model.cpu(), cfg.tracking.register_model_as)
        final = best
    return final
