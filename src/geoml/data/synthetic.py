"""Physics-based synthetic Sentinel-1 interferograms.

Each sample is a wrapped interferogram built from four parts:

1. Deformation from a Mogi point source (inflating or deflating magma chamber),
   projected onto the radar line of sight. Present in a fraction of samples.
2. Turbulent atmospheric delay: a power-law (fractal) random field. When strong it
   wraps into fringes that look like deformation, which gives realistic hard negatives.
3. A small orbital ramp.
4. Decorrelation noise whose spread depends on the coherence at each pixel.

The deformation mask marks pixels where the deformation phase exceeds half a fringe.
This lets tests, CI and smoke training run without downloading any real data, and the
same generator is used later to check the model behaves sensibly before real training.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SENTINEL1_WAVELENGTH_M = 0.05546576  # C-band


def wrap(phase: np.ndarray) -> np.ndarray:
    """Wrap phase to [-pi, pi)."""
    return (phase + np.pi) % (2.0 * np.pi) - np.pi


def fractal_noise(size: int, beta: float, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean, unit-std random field with a power spectrum proportional to k^-beta."""
    kx = np.fft.fftfreq(size)
    k = np.sqrt(kx[None, :] ** 2 + kx[:, None] ** 2)
    k[0, 0] = np.inf  # drop the DC component
    amplitude = k ** (-beta / 2.0)
    spectrum = amplitude * (
        rng.standard_normal((size, size)) + 1j * rng.standard_normal((size, size))
    )
    field_ = np.fft.ifft2(spectrum).real
    return (field_ - field_.mean()) / (field_.std() + 1e-12)


def mogi_los_displacement(
    size: int,
    pixel_m: float,
    x0_m: float,
    y0_m: float,
    depth_m: float,
    incidence_deg: float,
    heading_deg: float,
    poisson: float = 0.25,
) -> np.ndarray:
    """Line-of-sight displacement of a Mogi source with unit volume change (metres per m^3).

    The caller scales the result to the wanted amplitude, so the volume change is implicit.
    """
    coords = (np.arange(size) - size / 2.0) * pixel_m
    x, y = np.meshgrid(coords, -coords)  # east, north
    dx, dy = x - x0_m, y - y0_m
    r3 = (dx**2 + dy**2 + depth_m**2) ** 1.5
    c = (1.0 - poisson) / np.pi
    ue, un, uz = c * dx / r3, c * dy / r3, c * depth_m / r3

    inc, head = np.deg2rad(incidence_deg), np.deg2rad(heading_deg)
    # Unit vector from ground to a right-looking satellite, in (east, north, up).
    los_e, los_n, los_u = -np.sin(inc) * np.cos(head), np.sin(inc) * np.sin(head), np.cos(inc)
    return ue * los_e + un * los_n + uz * los_u


@dataclass(frozen=True)
class SyntheticConfig:
    size: int = 224
    pixel_m: float = 100.0  # LiCSAR products are about 100 m
    p_deformation: float = 0.5
    fringes: tuple[float, float] = (1.0, 6.0)  # peak deformation, in fringes
    depth_km: tuple[float, float] = (1.0, 6.0)
    atmosphere_std_rad: tuple[float, float] = (0.3, 2.5)
    atmosphere_beta: float = 8.0 / 3.0  # Kolmogorov turbulence
    ramp_fringes: float = 0.5
    coherence_range: tuple[float, float] = (0.15, 0.98)
    looks: tuple[int, int] = (4, 20)
    incidence_deg: tuple[float, float] = (30.0, 45.0)
    headings_deg: tuple[float, ...] = field(default=(-12.0, -168.0))  # ascending, descending


@dataclass
class SyntheticSample:
    phase: np.ndarray  # float32 [H, W], wrapped to [-pi, pi)
    coherence: np.ndarray  # float32 [H, W], in [0, 1]
    mask: np.ndarray  # uint8 [H, W], 1 where deformation exceeds half a fringe
    label: int  # 1 if the interferogram contains deformation
    params: dict[str, float]


def generate_sample(
    rng: np.random.Generator, cfg: SyntheticConfig = SyntheticConfig()
) -> SyntheticSample:
    n = cfg.size
    has_deformation = bool(rng.random() < cfg.p_deformation)
    params: dict[str, float] = {}

    deformation_phase = np.zeros((n, n))
    if has_deformation:
        half_extent = 0.3 * n * cfg.pixel_m  # keep the source in the central 60 %
        x0, y0 = rng.uniform(-half_extent, half_extent, size=2)
        depth = rng.uniform(*cfg.depth_km) * 1000.0
        incidence = rng.uniform(*cfg.incidence_deg)
        heading = float(rng.choice(cfg.headings_deg))
        los = mogi_los_displacement(n, cfg.pixel_m, x0, y0, depth, incidence, heading)
        n_fringes = rng.uniform(*cfg.fringes)
        sign = rng.choice([-1.0, 1.0])  # inflation or deflation
        los = sign * los / np.abs(los).max() * n_fringes * SENTINEL1_WAVELENGTH_M / 2.0
        deformation_phase = -4.0 * np.pi / SENTINEL1_WAVELENGTH_M * los
        params.update(
            x0_m=x0, y0_m=y0, depth_m=depth, fringes=n_fringes * sign, heading_deg=heading
        )

    atmosphere_std = rng.uniform(*cfg.atmosphere_std_rad)
    atmosphere = atmosphere_std * fractal_noise(n, cfg.atmosphere_beta, rng)

    ramp_x, ramp_y = rng.uniform(-1, 1, size=2) * cfg.ramp_fringes * 2.0 * np.pi
    grid = np.linspace(-0.5, 0.5, n)
    ramp = ramp_x * grid[None, :] + ramp_y * grid[:, None]

    lo, hi = cfg.coherence_range
    coherence = lo + (hi - lo) / (
        1.0 + np.exp(-1.5 * fractal_noise(n, 3.0, rng) - rng.uniform(-0.5, 1.5))
    )
    looks = rng.integers(cfg.looks[0], cfg.looks[1] + 1)
    # Cramer-Rao bound on interferometric phase spread, clipped for very low coherence.
    sigma = np.sqrt(1.0 - coherence**2) / (coherence * np.sqrt(2.0 * looks))
    noise = rng.standard_normal((n, n)) * np.minimum(sigma, np.pi)

    phase = wrap(deformation_phase + atmosphere + ramp + noise)
    mask = (np.abs(deformation_phase) > np.pi).astype(np.uint8)
    label = int(has_deformation and mask.any())
    params.update(atmosphere_std_rad=atmosphere_std, looks=float(looks))

    return SyntheticSample(
        phase=phase.astype(np.float32),
        coherence=coherence.astype(np.float32),
        mask=mask,
        label=label,
        params=params,
    )
