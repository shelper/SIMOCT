"""OCT interferogram-to-complex-field reconstruction (k-lin, dispersion comp, windowing, IFFT)."""

from __future__ import annotations

import math

import numpy as np

from octsim.config.schema import ReconConfig, SourceConfig
from octsim.optics.spectrum import build_spectrum_grid, dispersion_phase


def _window_weights(n_k: int, kind: str) -> np.ndarray:
    if kind == "hann":
        return np.hanning(n_k)
    if kind == "hamming":
        return np.hamming(n_k)
    if kind == "blackman":
        return np.blackman(n_k)
    if kind == "boxcar":
        return np.ones(n_k, dtype=np.float64)
    raise ValueError(f"Unknown window type: {kind}")


def reconstruct_oct(
    interferogram: np.ndarray,
    source_cfg: SourceConfig,
    recon_cfg: ReconConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct complex depth-resolved OCT field from raw interferogram.

    Args:
        interferogram: real array of shape (..., N_k, N_x) — supports 2D (N_k, N_x) or 3D (N_b, N_k, N_x).
        source_cfg: SourceConfig defining spectral sampling axes.
        recon_cfg: optional ReconConfig (window, zero padding, numerical dispersion comp).

    Returns:
        complex_oct: complex64 array of shape (..., N_z, N_x) where N_z = (N_k * pad) // 2 + 1.
        structure_db: float32 log-magnitude array normalized to 99.8th percentile = 0 dB.
        z_opl_um: float64 1D optical path depth axis in micrometers (one-sided, half round-trip).
    """
    if recon_cfg is None:
        recon_cfg = ReconConfig()

    spec = build_spectrum_grid(source_cfg)
    ig = np.asarray(interferogram, dtype=np.float64)
    is_2d = ig.ndim == 2
    if is_2d:
        ig = ig[None, :, :]
    if ig.ndim != 3:
        raise ValueError(f"Expected 2D or 3D interferogram, got shape {ig.shape}")

    n_b, n_k, n_x = ig.shape

    # Only subtract lateral-mean spectral DC in unbalanced mode; in balanced mode
    # DC is already optically cancelled, and lateral mean subtraction would erase flat reflectors!
    if not source_cfg.balanced_detection:
        dc = np.mean(ig, axis=(0, 2), keepdims=True)
        ig = ig - dc

    # Resample lambda-linear spectrometer data onto uniform k-grid
    if not spec.is_k_linear:
        from scipy.interpolate import CubicSpline

        order = np.argsort(spec.k_rad_um)
        k_src = spec.k_rad_um[order]
        ig_sorted = ig[:, order, :]
        # Interpolate along axis=1 for all B-scans and A-lines at once
        flat = ig_sorted.transpose(1, 0, 2).reshape(n_k, -1)
        cs = CubicSpline(k_src, flat, axis=0, bc_type="natural")
        ig = cs(spec.k_linear_rad_um).reshape(n_k, n_b, n_x).transpose(1, 0, 2)

    # Numerical dispersion compensation
    if recon_cfg.dispersion_comp_beta2_fs2 != 0.0 or recon_cfg.dispersion_comp_beta3_fs3 != 0.0:
        phi_comp = dispersion_phase(
            spec.k_linear_rad_um,
            spec.k0_rad_um,
            recon_cfg.dispersion_comp_beta2_fs2,
            recon_cfg.dispersion_comp_beta3_fs3,
        )
        # Apply as analytic signal phase correction via Hilbert-free complex multiplication
        ig_c = ig * np.exp(1j * phi_comp)[None, :, None]
    else:
        ig_c = ig

    win = _window_weights(n_k, recon_cfg.window)
    win = win / max(float(np.mean(win)), 1e-12)
    windowed = ig_c * win[None, :, None]

    n_fft = n_k * max(1, recon_cfg.zero_pad_factor)
    n_z = n_fft // 2 + 1
    # Standard FD-OCT: ifft(exp(-1j * k * opl)) peaks at positive index corresponding to opl/2
    cplx = np.fft.ifft(windowed, n=n_fft, axis=1)[:, :n_z, :] * n_fft

    # Round-trip OPL bin spacing = 2*pi / (n_fft * dk) -> one-sided optical depth = OPL / 2
    opl_step = (2.0 * math.pi) / (n_fft * spec.dk_linear_rad_um)
    z_opl_um = np.arange(n_z, dtype=np.float64) * (0.5 * opl_step)

    amp = np.abs(cplx)
    ref = float(np.percentile(amp, 99.8)) if amp.size > 0 else 1.0
    ref = max(ref, 1e-12)
    structure_db = (20.0 * np.log10(np.maximum(amp / ref, 1e-6))).astype(np.float32)

    cplx_out = cplx.astype(np.complex64)
    if is_2d:
        return cplx_out[0], structure_db[0], z_opl_um
    return cplx_out, structure_db, z_opl_um


def reconstruct_complex_field(
    e_sample: np.ndarray,
    source_cfg: SourceConfig,
    recon_cfg: ReconConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct depth-resolved complex field directly from E_s(k, x) (e.g. SS/MS diagnostics)."""
    if recon_cfg is None:
        recon_cfg = ReconConfig()
    spec = build_spectrum_grid(source_cfg)
    e = np.asarray(e_sample, dtype=np.complex128)
    is_2d = e.ndim == 2
    if is_2d:
        e = e[None, :, :]
    n_b, n_k, n_x = e.shape
    e = e * np.sqrt(spec.s_k)[None, :, None]
    if not spec.is_k_linear:
        from scipy.interpolate import CubicSpline

        order = np.argsort(spec.k_rad_um)
        k_src = spec.k_rad_um[order]
        flat = e[:, order, :].transpose(1, 0, 2).reshape(n_k, -1)
        cs_r = CubicSpline(k_src, flat.real, axis=0)
        cs_i = CubicSpline(k_src, flat.imag, axis=0)
        e = (cs_r(spec.k_linear_rad_um) + 1j * cs_i(spec.k_linear_rad_um)).reshape(n_k, n_b, n_x).transpose(1, 0, 2)
    win = _window_weights(n_k, recon_cfg.window)
    win = win / max(float(np.mean(win)), 1e-12)
    n_fft = n_k * max(1, recon_cfg.zero_pad_factor)
    n_z = n_fft // 2 + 1
    cplx = np.fft.ifft(e * win[None, :, None], n=n_fft, axis=1)[:, :n_z, :] * n_fft
    opl_step = (2.0 * math.pi) / (n_fft * spec.dk_linear_rad_um)
    z_opl_um = np.arange(n_z, dtype=np.float64) * (0.5 * opl_step)
    amp = np.abs(cplx)
    ref = max(float(np.percentile(amp, 99.8)) if amp.size > 0 else 1.0, 1e-12)
    db = (20.0 * np.log10(np.maximum(amp / ref, 1e-6))).astype(np.float32)
    if is_2d:
        return cplx[0].astype(np.complex64), db[0], z_opl_um
    return cplx.astype(np.complex64), db, z_opl_um
