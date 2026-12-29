"""Broadband OCT light source spectrum, wavenumber axes, dispersion, and sensitivity roll-off."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from octsim.config.schema import SourceConfig

C_UM_PER_FS = 0.299792458  # speed of light in um/fs


@dataclass(frozen=True)
class SpectrumGrid:
    """Precomputed spectral sampling grid and interferometer transfer terms."""

    k_rad_um: np.ndarray        # sampled wavenumbers (rad/um) in acquisition order
    lambda_um: np.ndarray       # corresponding vacuum wavelengths (um)
    k_linear_rad_um: np.ndarray # uniform k-grid for FFT reconstruction
    s_k: np.ndarray             # normalized power spectrum S(k) (sum = n_k, peak <= ~const)
    disp_phase_rad: np.ndarray  # chromatic dispersion phase mismatch Phi_disp(k)
    k0_rad_um: float
    dk_linear_rad_um: float
    is_k_linear: bool


def _spectral_envelope(lam_um: np.ndarray, cfg: SourceConfig) -> np.ndarray:
    lam0 = cfg.center_wavelength_um
    fwhm = cfg.bandwidth_fwhm_um
    d = lam_um - lam0
    if cfg.spectral_shape == "gaussian":
        sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        env = np.exp(-0.5 * (d / sigma) ** 2)
    elif cfg.spectral_shape == "super_gaussian":
        p = cfg.super_gaussian_order
        half = 0.5 * fwhm
        env = np.exp(-math.log(2.0) * (np.abs(d) / half) ** p)
    elif cfg.spectral_shape == "lorentzian":
        gamma = 0.5 * fwhm
        env = (gamma * gamma) / (d * d + gamma * gamma)
    else:
        raise ValueError(f"Unknown spectral_shape: {cfg.spectral_shape}")
    # Normalize so mean power per spectral pixel is 1.0
    mean_p = float(np.mean(env))
    return env / max(mean_p, 1e-12)


def dispersion_phase(
    k_rad_um: np.ndarray,
    k0_rad_um: float,
    beta2_fs2: float,
    beta3_fs3: float,
) -> np.ndarray:
    """Chromatic dispersion phase mismatch Phi(k) = (1/2) b2 dw^2 + (1/6) b3 dw^3."""
    if beta2_fs2 == 0.0 and beta3_fs3 == 0.0:
        return np.zeros_like(k_rad_um, dtype=np.float64)
    dw = (k_rad_um - k0_rad_um) * C_UM_PER_FS  # rad/fs
    return 0.5 * beta2_fs2 * (dw**2) + (1.0 / 6.0) * beta3_fs3 * (dw**3)


def rolloff_amplitude(depth_um: float | np.ndarray, rolloff_db_per_mm: float) -> float | np.ndarray:
    """SD-OCT spectrometer depth-dependent sensitivity roll-off (field amplitude factor)."""
    if rolloff_db_per_mm <= 0.0:
        if isinstance(depth_um, np.ndarray):
            return np.ones_like(depth_um, dtype=np.float64)
        return 1.0
    depth_mm = np.abs(depth_um) * 1e-3
    return 10.0 ** (-rolloff_db_per_mm * depth_mm / 20.0)


def build_spectrum_grid(cfg: SourceConfig) -> SpectrumGrid:
    """Build spectral sampling axes, power spectrum, and dispersion phase from SourceConfig."""
    k_lin = np.linspace(cfg.k_min_rad_um, cfg.k_max_rad_um, cfg.n_k, dtype=np.float64)
    if cfg.measured_k_rad_um is not None:
        k_axis = np.asarray(cfg.measured_k_rad_um, dtype=np.float64)
        lam_axis = 2.0 * math.pi / k_axis
        is_k_lin = np.array_equal(k_axis, k_lin)
    elif cfg.sampling_domain == "k_linear":
        k_axis = k_lin.copy()
        lam_axis = 2.0 * math.pi / k_axis
        is_k_lin = True
    else:
        # Ascending wavelength -> descending k; flip so k increases monotonically like k_linear
        lam_axis = np.linspace(cfg.lambda_max_um, cfg.lambda_min_um, cfg.n_k, dtype=np.float64)
        k_axis = 2.0 * math.pi / lam_axis
        is_k_lin = False

    s_k = _spectral_envelope(lam_axis, cfg)
    disp = dispersion_phase(k_axis, cfg.k0_rad_um, cfg.dispersion_beta2_fs2, cfg.dispersion_beta3_fs3)
    dk_lin = float((k_lin[-1] - k_lin[0]) / max(cfg.n_k - 1, 1))
    return SpectrumGrid(
        k_rad_um=k_axis,
        lambda_um=lam_axis,
        k_linear_rad_um=k_lin,
        s_k=s_k,
        disp_phase_rad=disp,
        k0_rad_um=cfg.k0_rad_um,
        dk_linear_rad_um=dk_lin,
        is_k_linear=is_k_lin,
    )
