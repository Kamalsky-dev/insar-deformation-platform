"""Phase-aware augmentations and input encoding for interferograms.

Wrapped phase is an angle, so it needs care:

- It is encoded as (sin, cos) rather than raw radians. Raw radians put -pi and +pi at
  opposite ends of the input range even though they are the same angle.
- Adding a constant to the whole interferogram changes nothing physical (the absolute
  phase of an interferogram is arbitrary), so a random offset is a free augmentation.
- Negating the phase is the same as swapping the primary and secondary dates. Deformation
  is still deformation, so the label and mask stay the same.
- Flips and 90 degree rotations move phase, coherence and mask together.
"""

from __future__ import annotations

import math

import torch


def wrap(phase: torch.Tensor) -> torch.Tensor:
    return torch.remainder(phase + math.pi, 2.0 * math.pi) - math.pi


def encode_phase(phase: torch.Tensor) -> torch.Tensor:
    """[..., H, W] wrapped phase -> [..., 2, H, W] (sin, cos)."""
    return torch.stack((torch.sin(phase), torch.cos(phase)), dim=-3)


class PhaseAugment:
    """Random augmentations applied to every spatial field of a sample together."""

    def __init__(
        self,
        p_flip: float = 0.5,
        p_rot90: float = 0.75,
        p_offset: float = 1.0,
        p_conjugate: float = 0.5,
        generator: torch.Generator | None = None,
    ) -> None:
        self.p_flip = p_flip
        self.p_rot90 = p_rot90
        self.p_offset = p_offset
        self.p_conjugate = p_conjugate
        self.generator = generator

    def _rand(self) -> float:
        return float(torch.rand((), generator=self.generator))

    def __call__(
        self, fields: dict[str, torch.Tensor], phase_key: str = "phase"
    ) -> dict[str, torch.Tensor]:
        """`fields` maps names to [..., H, W] tensors. Returns a new dict.

        Geometric changes apply to every field. The phase-only changes (offset, conjugation)
        are skipped when there is no `phase_key` field, e.g. for RGB-rendered interferograms.
        """
        out = dict(fields)
        if self._rand() < self.p_flip:
            out = {k: torch.flip(v, dims=(-1,)) for k, v in out.items()}
        if self._rand() < self.p_flip:
            out = {k: torch.flip(v, dims=(-2,)) for k, v in out.items()}
        if self._rand() < self.p_rot90:
            k_rot = int(torch.randint(1, 4, (), generator=self.generator))
            out = {k: torch.rot90(v, k_rot, dims=(-2, -1)) for k, v in out.items()}

        if phase_key not in out:
            return {k: v.contiguous() for k, v in out.items()}
        phase = out[phase_key]
        if self._rand() < self.p_conjugate:
            phase = -phase
        if self._rand() < self.p_offset:
            phase = phase + (self._rand() * 2.0 - 1.0) * math.pi
        out[phase_key] = wrap(phase)
        return {k: v.contiguous() for k, v in out.items()}
