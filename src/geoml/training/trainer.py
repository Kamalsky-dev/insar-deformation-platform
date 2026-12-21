"""Training loop: bf16 autocast, cosine schedule with warmup, MLflow tracking.

Kept deliberately plain (no Lightning) so every step is visible and easy to profile.
"""

from __future__ import annotations

import logging
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler, Sampler, WeightedRandomSampler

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
    model,
    loader,
    loss_fn,
    device,
    amp_dtype,
    drop: tuple[str, ...] = (),
    threshold: float = 0.5,
    tune_threshold: bool = False,
) -> dict[str, float]:
    """Evaluate, optionally with some modalities removed from the inputs.

    With `tune_threshold`, also report the F1-maximising threshold on this data
    (`tuned_threshold`, `tuned_f1`). Tune on val, then apply that threshold to test.
    """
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
    metrics = acc.compute(threshold)
    if tune_threshold:
        metrics["tuned_threshold"], metrics["tuned_f1"] = acc.best_f1_threshold()
    metrics["loss"] = float(np.mean(losses)) if losses else float("nan")
    return metrics


def build_sampler(dataset, cfg: ExperimentConfig) -> Sampler:
    """Oversample positives to `train.positive_fraction` of each epoch, if configured.

    Needs a dataset with a `labels` array. Otherwise, plain shuffling.
    """
    fraction = cfg.train.positive_fraction
    if fraction is None:
        return RandomSampler(dataset)
    labels = getattr(dataset, "labels", None)
    if labels is None:
        raise ValueError("train.positive_fraction needs a dataset that exposes `labels`")
    labels = np.asarray(labels)
    n_pos = int((labels == 1).sum())
    n_neg = labels.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return RandomSampler(dataset)
    weights = np.where(labels == 1, fraction / n_pos, (1.0 - fraction) / n_neg)
    num_samples = cfg.train.samples_per_epoch or labels.size
    log.info(
        "balanced sampling: %d positives, %d negatives, %.0f%% positive per epoch",
        n_pos,
        n_neg,
        100 * fraction,
    )
    return WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double), num_samples, replacement=True
    )


def build_param_groups(
    model: torch.nn.Module, lr: float, backbone_lr_scale: float
) -> list[dict[str, Any]]:
    """Head parameters at `lr` first, then encoder parameters at `lr * backbone_lr_scale`.

    Models without `parameter_groups()` train as one group at `lr`.
    """
    split = getattr(model, "parameter_groups", None)
    if split is None or backbone_lr_scale == 1.0:
        return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    groups = split()
    return [
        {"params": groups["head"], "lr": lr},
        {"params": groups["backbone"], "lr": lr * backbone_lr_scale},
    ]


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
    train_loader = DataLoader(
        train_ds, sampler=build_sampler(train_ds, cfg), drop_last=True, **loader_kw
    )
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    model = build_model(cfg.model).to(device)
    loss_fn = MultiTaskLoss(cfg.loss, cfg.model.num_classes).to(device)
    optimizer = torch.optim.AdamW(
        build_param_groups(model, cfg.train.lr, cfg.train.backbone_lr_scale),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    total_steps = cfg.train.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, cosine_with_warmup(total_steps, int(cfg.train.warmup_fraction * total_steps))
    )

    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    best_path.unlink(missing_ok=True)  # never reload a checkpoint from an earlier run
    tracker = Tracker(cfg.tracking)
    tags = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "n_parameters": str(count_parameters(model)),
        "torch_version": torch.__version__,
    }
    optional = [m.name for m in cfg.model.modalities if not m.required]

    select = cfg.train.select_metric
    best_score, step = -float("inf"), 0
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
                            "train/lr_backbone": scheduler.get_last_lr()[-1],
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

            score = val[select]
            improved = bool(np.isfinite(score) and score > best_score)
            if improved or not best_path.exists():
                best_score = score if improved else best_score
                torch.save(
                    {"model": model.state_dict(), "config": cfg.model_dump(mode="json")}, best_path
                )
            final = val

        # Reload the best weights, then measure how the model copes without each optional input.
        # This is the "ablation" for free: same weights, no retraining.
        model.load_state_dict(
            torch.load(best_path, map_location=device, weights_only=True)["model"]
        )
        # Pick the decision threshold on val; the test split then uses it unchanged.
        best = evaluate(model, val_loader, loss_fn, device, amp_dtype, tune_threshold=True)
        threshold = best["tuned_threshold"]
        best = evaluate(model, val_loader, loss_fn, device, amp_dtype, threshold=threshold)
        tracker.log_metrics({f"best/{k}": v for k, v in best.items()}, step)
        for name in optional:
            ablated = evaluate(
                model, val_loader, loss_fn, device, amp_dtype, drop=(name,), threshold=threshold
            )
            tracker.log_metrics({f"best_without_{name}/{k}": v for k, v in ablated.items()}, step)
        if cfg.train.evaluate_test:
            test_loader = DataLoader(build_dataset(cfg.data, "test"), shuffle=False, **loader_kw)
            test = evaluate(model, test_loader, loss_fn, device, amp_dtype, threshold=threshold)
            tracker.log_metrics({f"test/{k}": v for k, v in test.items()}, step)
            log.info("test %s", {k: round(v, 4) for k, v in test.items()})
            best = best | {f"test_{k}": v for k, v in test.items()}
        checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
        checkpoint["threshold"] = threshold
        torch.save(checkpoint, best_path)
        tracker.log_artifact(best_path, "checkpoints")
        if cfg.tracking.register_model_as:
            tracker.log_model(model.cpu(), cfg.tracking.register_model_as)
        final = best
    return final
