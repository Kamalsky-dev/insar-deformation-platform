"""Multi-branch fusion network for interferograms.

    phase (sin, cos) --> encoder --+                        +--> classification head
                                   +--> fusion per scale ---+
    coherence -------> encoder --+                        +--> segmentation decoder

- **One encoder per modality.** Phase and coherence have very different statistics, so
  each gets its own encoder. Adding a modality (DEM, amplitude) means adding a config
  entry, not changing code.
- **Cheap fusion at fine scales (strides 4 and 8).** Features are concatenated and mixed
  with a 1x1 convolution. These high-resolution maps feed the decoder's skip connections.
- **Cross-modal attention at coarse scales (strides 16 and 32).** Tokens from all
  modalities go through joint self-attention, so a phase token can look at coherence
  anywhere in the scene. A shared 2D position embedding keeps tokens from different
  modalities aligned by location. A per-pixel gate then merges the modalities back into
  one map.
- **Pluggable encoders.** `model.encoder` picks the small residual CNN trained from
  scratch or any timm backbone (optionally with pretrained weights) that has feature maps
  at strides 4, 8, 16 and 32. Everything after the encoders adapts to its widths.
- **Modality dropout.** During training, optional modalities are randomly dropped per
  sample and replaced by a learned "missing" token, which is masked out of attention.
  The same mechanism lets the deployed model run with any subset of optional inputs,
  and evaluating with a branch switched off is an ablation that needs no retraining.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from geoml.config import ModelConfig
from geoml.models.blocks import ConvNormAct, TransformerBlock, build_encoder, sincos_pos_embed_2d


class ConcatFusion(nn.Module):
    def __init__(self, n_modalities: int, channels: int) -> None:
        super().__init__()
        self.mix = ConvNormAct(n_modalities * channels, channels, kernel=1)

    def forward(self, feats: list[torch.Tensor], present: torch.Tensor) -> torch.Tensor:
        # present: [B, M] bool. Absent modalities contribute zeros.
        gated = [f * present[:, i, None, None, None].to(f.dtype) for i, f in enumerate(feats)]
        return self.mix(torch.cat(gated, dim=1))


class CrossModalAttentionFusion(nn.Module):
    def __init__(self, n_modalities: int, dim: int, heads: int, depth: int) -> None:
        super().__init__()
        self.modality_embed = nn.Parameter(torch.zeros(n_modalities, dim))
        self.missing_token = nn.Parameter(torch.zeros(n_modalities, dim))
        self.blocks = nn.ModuleList(TransformerBlock(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Linear(dim, 1)
        nn.init.trunc_normal_(self.modality_embed, std=0.02)
        nn.init.trunc_normal_(self.missing_token, std=0.02)

    def forward(self, feats: list[torch.Tensor], present: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feats[0].shape
        n_tok = h * w
        pos = sincos_pos_embed_2d(h, w, c, feats[0].device).to(feats[0].dtype)

        tokens, pad = [], []
        for i, f in enumerate(feats):
            t = f.flatten(2).transpose(1, 2)  # [B, HW, C]
            is_present = present[:, i, None, None]
            t = torch.where(is_present, t, self.missing_token[i].to(t.dtype).expand_as(t))
            tokens.append(t + pos + self.modality_embed[i].to(t.dtype))
            pad.append((~present[:, i, None]).expand(b, n_tok))
        x = torch.cat(tokens, dim=1)  # [B, M*HW, C]
        key_padding_mask = torch.cat(pad, dim=1)  # True = ignore

        for blk in self.blocks:
            x = blk(x, key_padding_mask)
        x = self.norm(x).view(b, len(feats), n_tok, c)

        # Per-location softmax gate over the modalities that are present.
        logits = self.gate(x).squeeze(-1)  # [B, M, HW]
        logits = logits.masked_fill(~present[:, :, None], torch.finfo(logits.dtype).min)
        weights = logits.softmax(dim=1).unsqueeze(-1)
        fused = (weights * x).sum(dim=1)  # [B, HW, C]
        return fused.transpose(1, 2).reshape(b, c, h, w)


class AttentionPool(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        nn.init.trunc_normal_(self.query, std=0.02)

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        t = self.norm(fmap.flatten(2).transpose(1, 2))
        q = self.query.expand(t.shape[0], -1, -1).to(t.dtype)
        return self.attn(q, t, t, need_weights=False)[0].squeeze(1)


class FPNDecoder(nn.Module):
    def __init__(self, in_channels: tuple[int, ...], dim: int) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(c, dim, 1) for c in in_channels)
        self.smooth = nn.ModuleList(ConvNormAct(dim, dim) for _ in in_channels[:-1])
        self.head = nn.Sequential(ConvNormAct(dim, dim), nn.Conv2d(dim, 1, 1))

    def forward(self, feats: list[torch.Tensor], out_size: tuple[int, int]) -> torch.Tensor:
        x = self.lateral[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            x = F.interpolate(x, size=feats[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.smooth[i](x + self.lateral[i](feats[i]))
        return F.interpolate(self.head(x), size=out_size, mode="bilinear", align_corners=False)


class MultiBranchFusionNet(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.modalities = [m.name for m in cfg.modalities]
        # A plain list: checking it stays static under torch.export (ONNX export).
        self.required = [m.required for m in cfg.modalities]
        self.encoders = nn.ModuleDict(
            {
                m.name: build_encoder(
                    cfg.encoder, m.channels, cfg.widths, cfg.depths, pretrained=cfg.pretrained
                )
                for m in cfg.modalities
            }
        )
        n = len(cfg.modalities)
        # The encoder decides the widths: `cfg.widths` for the residual CNN, the stage
        # widths of the backbone for a timm encoder.
        w = next(iter(self.encoders.values())).out_channels
        for c in w[2:]:
            if c % cfg.fusion_heads:
                raise ValueError(
                    f"encoder width {c} is not divisible by fusion_heads={cfg.fusion_heads}"
                )
        self.fusions = nn.ModuleList(
            [
                ConcatFusion(n, w[0]),
                ConcatFusion(n, w[1]),
                CrossModalAttentionFusion(n, w[2], cfg.fusion_heads, cfg.fusion_depth),
                CrossModalAttentionFusion(n, w[3], cfg.fusion_heads, cfg.fusion_depth),
            ]
        )
        self.decoder = FPNDecoder(w, cfg.decoder_dim)
        self.pool = AttentionPool(w[3], cfg.fusion_heads)
        self.cls_head = nn.Sequential(
            nn.Linear(w[3], w[3]), nn.GELU(), nn.Linear(w[3], cfg.num_classes)
        )

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Encoder parameters apart from the rest, so they can train at a lower rate."""
        groups: dict[str, list[nn.Parameter]] = {"backbone": [], "head": []}
        for name, p in self.named_parameters():
            if p.requires_grad:
                groups["backbone" if name.startswith("encoders.") else "head"].append(p)
        return groups

    def _presence(
        self, inputs: dict[str, torch.Tensor], batch: int, device: torch.device
    ) -> torch.Tensor:
        present = torch.stack(
            [
                torch.full((batch,), name in inputs, dtype=torch.bool, device=device)
                for name in self.modalities
            ],
            dim=1,
        )
        if self.training and self.cfg.modality_dropout > 0:
            drop = torch.rand(present.shape, device=device) < self.cfg.modality_dropout
            drop &= ~torch.tensor(self.required, device=device)[None]
            present &= ~drop
        return present

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        missing_required = [
            m for m, r in zip(self.modalities, self.required, strict=True) if r and m not in inputs
        ]
        if missing_required:
            raise KeyError(f"required modalities missing from inputs: {missing_required}")
        ref = next(inputs[m] for m in self.modalities if m in inputs)
        b, _, h, w = ref.shape
        present = self._presence(inputs, b, ref.device)

        per_modality: list[list[torch.Tensor]] = []
        for name in self.modalities:
            if name in inputs:
                per_modality.append(self.encoders[name](inputs[name]))
            else:
                per_modality.append([])  # filled with zeros below once shapes are known
        shapes = next(f for f in per_modality if f)
        per_modality = [f or [torch.zeros_like(s) for s in shapes] for f in per_modality]

        fused = [
            fusion([feats[level] for feats in per_modality], present)
            for level, fusion in enumerate(self.fusions)
        ]
        seg_logits = self.decoder(fused, (h, w))
        cls_logits = self.cls_head(self.pool(fused[-1]))
        return {"cls_logits": cls_logits, "seg_logits": seg_logits}
