"""Lightweight pure-NumPy Kasai phase-shift method (PSM) fallback for offline Doppler display."""

from __future__ import annotations

import time

import numpy as np

from octsim.recon.provider import FlowReconstructionResult


def _box_filter_2d(arr: np.ndarray, kz: int, kx: int) -> np.ndarray:
    """Fast separable edge-replicated 2D box filter using pure NumPy cumulative sums."""
    out = np.asarray(arr, dtype=np.float32)
    nz, nx = out.shape
    if nz == 0 or nx == 0:
        return out

    kz = max(1, int(kz))
    kx = max(1, int(kx))
    if kz > 1:
        p0 = kz // 2
        p1 = kz - 1 - p0
        padded = np.pad(out, ((p0, p1), (0, 0)), mode="edge")
        csum = np.zeros((padded.shape[0] + 1, nx), dtype=np.float64)
        np.cumsum(padded, axis=0, out=csum[1:])
        out = ((csum[kz:] - csum[:-kz]) / float(kz)).astype(np.float32)

    if kx > 1:
        p0 = kx // 2
        p1 = kx - 1 - p0
        padded = np.pad(out, ((0, 0), (p0, p1)), mode="edge")
        csum = np.zeros((nz, padded.shape[1] + 1), dtype=np.float64)
        np.cumsum(padded, axis=1, out=csum[:, 1:])
        out = ((csum[:, kx:] - csum[:, :-kx]) / float(kx)).astype(np.float32)

    return out


def compute_psm_fallback(
    complex_oct: np.ndarray,
    win_z: int = 5,
    win_x: int = 5,
) -> FlowReconstructionResult:
    """Compute local Kasai phase-shift Doppler map with common-mode bulk phase removal.

    Accepts a 2D ``(N_z, N_x)`` or 3D ``(N_b, N_z, N_x)`` complex OCT array and returns
    a ``FlowReconstructionResult`` with matching output shape.
    """
    t0 = time.perf_counter()
    raw = np.asarray(complex_oct)
    was_2d = raw.ndim == 2
    if was_2d:
        arr = raw[None, :, :].astype(np.complex64, copy=False)
    elif raw.ndim == 3:
        arr = raw.astype(np.complex64, copy=False)
    else:
        raise ValueError(f"Expected 2D or 3D complex OCT array, got shape {raw.shape}.")

    n_b, n_z, n_x = arr.shape
    out = np.zeros((n_b, n_z, n_x), dtype=np.float32)
    if n_x >= 2 and n_z >= 1 and n_b >= 1:
        corr = np.empty_like(arr, dtype=np.complex64)
        corr[:, :, :-1] = np.conj(arr[:, :, :-1]) * arr[:, :, 1:]
        corr[:, :, -1] = corr[:, :, -2]

        # Common-mode bulk axial motion removal per A-line pair
        bulk = np.angle(np.sum(corr, axis=1, keepdims=True))
        corr *= np.exp(-1j * bulk).astype(np.complex64)

        for b in range(n_b):
            re = _box_filter_2d(corr[b].real, win_z, win_x)
            im = _box_filter_2d(corr[b].imag, win_z, win_x)
            out[b] = np.angle(re + 1j * im).astype(np.float32)

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
    values = out[0] if was_2d else out
    return FlowReconstructionResult(
        values=values,
        algorithm="psm",
        label="PSM (offline fallback)",
        unit="rad",
        signed=True,
        suggested_vmin=-float(np.pi),
        suggested_vmax=float(np.pi),
        elapsed_ms=elapsed_ms,
        provider_id="local_psm",
    )
