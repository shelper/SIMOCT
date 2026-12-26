"""3D Gaussian beam optics, confocal gating, and stratified pupil launch utilities."""

from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True)
def beam_waist_at_z(z: float, z_focus: float, w0: float, z_r: float) -> float:
    """1/e^2 Gaussian beam radius w(z) at depth z."""
    dz = z - z_focus
    return w0 * math.sqrt(1.0 + (dz / z_r) ** 2)


@njit(cache=True)
def gouy_phase(z: float, z_focus: float, z_r: float) -> float:
    """Gaussian beam Gouy phase shift atan((z - z_focus) / z_R)."""
    return math.atan((z - z_focus) / z_r)


@njit(cache=True)
def gaussian_launch_direction(
    x_rel: float,
    y_rel: float,
    z: float,
    z_focus: float,
    z_r: float,
) -> tuple[float, float, float]:
    """Unit direction vector perpendicular to Gaussian wavefront at (x_rel, y_rel, z)."""
    dz = z - z_focus
    if abs(dz) < 1e-9:
        return 0.0, 0.0, 1.0
    r_z = -dz * (1.0 + (z_r / dz) ** 2)
    tx = -x_rel / r_z
    ty = -y_rel / r_z
    inv_norm = 1.0 / math.sqrt(1.0 + tx * tx + ty * ty)
    return tx * inv_norm, ty * inv_norm, inv_norm


@njit(cache=True)
def confocal_coupling_weight(
    x_rel: float,
    y_rel: float,
    z: float,
    z_focus: float,
    w0: float,
    z_r: float,
    cos_to_det: float,
    cos_accept: float,
) -> float:
    """Amplitude coupling weight of a scattered wave into the confocal single-mode fiber."""
    w_z = beam_waist_at_z(z, z_focus, w0, z_r)
    r2 = x_rel * x_rel + y_rel * y_rel
    # Gaussian lateral mode overlap (amplitude) + beam-waist inverse scaling (1/w(z))
    lat_mode = (w0 / w_z) * math.exp(-r2 / (w_z * w_z))
    # Smooth NA roll-off around objective acceptance cone (avoids hard binary cliff noise)
    if cos_to_det <= 0.0:
        return 0.0
    if cos_to_det >= cos_accept:
        na_weight = 1.0
    else:
        na_span = max(1.0 - cos_accept, 1e-4)
        delta = (cos_accept - cos_to_det) / na_span
        na_weight = math.exp(-4.0 * delta * delta)
    return lat_mode * na_weight


def _halton_sequence(n: int, base: int) -> np.ndarray:
    """Low-discrepancy Halton sequence in (0, 1)."""
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        f = 1.0
        r = 0.0
        idx = i + 1
        while idx > 0:
            f /= base
            r += f * (idx % base)
            idx //= base
        out[i] = min(max(r, 1e-9), 1.0 - 1e-9)
    return out


def generate_stratified_pupil_offsets(
    n_photons: int,
    w_launch_um: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate stratified 2D Gaussian beam launch positions (x_rel, y_rel) at tissue surface.

    Shared across A-lines (Common Random Numbers) so static tissue maintains high
    inter-A-line phase coherence even at modest photon counts.
    """
    u1 = _halton_sequence(n_photons, 2)
    u2 = _halton_sequence(n_photons, 3)
    # 1/e^2 intensity radius = w_launch_um -> std = w_launch_um / 2 for Gaussian field amplitude
    sigma = w_launch_um * 0.5
    rad = sigma * np.sqrt(-2.0 * np.log(u1))
    theta = 2.0 * math.pi * u2
    return (rad * np.cos(theta)).astype(np.float64), (rad * np.sin(theta)).astype(np.float64)
