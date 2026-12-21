"""Building blocks: a small residual CNN encoder and transformer layers."""

from __future__ import annotations

import math

import torch
from torch import nn


class ConvNormAct(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, kernel: int = 3, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(c_in, c_out, kernel, stride, padding=kernel // 2, bias=False),
            nn.BatchNorm2d(c_out),
            nn.GELU(),
        )


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            ConvNormAct(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.body(x))


class ResidualEncoder(nn.Module):
    """Four-stage CNN encoder. Returns feature maps at strides 4, 8, 16 and 32."""

    def __init__(self, in_channels: int, widths: tuple[int, ...], depths: tuple[int, ...]) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            ConvNormAct(in_channels, widths[0] // 2, stride=2),
            ConvNormAct(widths[0] // 2, widths[0], stride=2),
        )
        stages = []
        c_prev = widths[0]
        for i, (w, d) in enumerate(zip(widths, depths, strict=True)):
            down = nn.Identity() if i == 0 else ConvNormAct(c_prev, w, stride=2)
            stages.append(nn.Sequential(down, *[ResidualBlock(w) for _ in range(d)]))
            c_prev = w
        self.stages = nn.ModuleList(stages)
        self.out_channels = tuple(widths)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats


class TimmEncoder(nn.Module):
    """A timm backbone that returns feature maps at strides 4, 8, 16 and 32.

    With `pretrained=True` the weights come from the timm hub (downloaded once, then
    cached). An input with other than 3 channels gets its first convolution adapted by timm.
    """

    def __init__(self, name: str, in_channels: int, pretrained: bool) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("timm encoders need `pip install timm`") from e

        self.body = timm.create_model(
            name, pretrained=pretrained, features_only=True, in_chans=in_channels
        )
        info = self.body.feature_info
        reductions = info.reduction()
        try:
            self.indices = [reductions.index(s) for s in (4, 8, 16, 32)]
        except ValueError:
            raise ValueError(
                f"encoder {name!r} has feature strides {reductions}; need 4, 8, 16 and 32"
            ) from None
        channels = info.channels()
        self.out_channels = tuple(channels[i] for i in self.indices)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = self.body(x)
        return [feats[i] for i in self.indices]


def build_encoder(
    name: str,
    in_channels: int,
    widths: tuple[int, ...],
    depths: tuple[int, ...],
    pretrained: bool = False,
) -> ResidualEncoder | TimmEncoder:
    if name == "residual":
        return ResidualEncoder(in_channels, widths, depths)
    return TimmEncoder(name, in_channels, pretrained)


class TransformerBlock(nn.Module):
    """Pre-norm self-attention block that accepts a key padding mask."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


def sincos_pos_embed_2d(h: int, w: int, dim: int, device: torch.device) -> torch.Tensor:
    """Fixed 2D sine-cosine position embedding, shape [h*w, dim]."""
    if dim % 4:
        raise ValueError("dim must be divisible by 4")
    quarter = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(quarter, device=device, dtype=torch.float32) / quarter))
    ys, xs = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    out_y = ys.reshape(-1, 1) * omega[None]
    out_x = xs.reshape(-1, 1) * omega[None]
    return torch.cat([out_y.sin(), out_y.cos(), out_x.sin(), out_x.cos()], dim=1) / math.sqrt(2)
