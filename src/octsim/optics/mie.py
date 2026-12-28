"""Pure-Python Numba-accelerated Mie scattering and Two-Term Gegenbauer (TT) phase functions.

Replaces legacy MATLAB MatScat scripts (TT_para_gen.m, mus_gen.m) with exact
miepython v3 calculations, float64 TT PDF/sampling kernels, and disk caching.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MIEPYTHON_USE_JIT", "1")

import numpy as np
from numba import njit

CACHE_DIR = Path.home() / ".cache" / "octsim" / "mie"


@dataclass(frozen=True)
class TTParams:
    """Five-parameter Two-Term Gegenbauer scattering phase function."""

    gf: float
    gb: float
    alpha_f: float
    alpha_b: float
    C: float  # weight on forward lobe, (1 - C) on backward lobe

    def as_array(self) -> np.ndarray:
        return np.array([self.gf, self.gb, self.alpha_f, self.alpha_b, self.C], dtype=np.float64)


@dataclass(frozen=True)
class MieProperties:
    """Wavelength-resolved Mie scattering properties for a spherical scatterer population."""

    wavelengths_um: np.ndarray
    q_sca: np.ndarray
    q_ext: np.ndarray
    q_back: np.ndarray
    g: np.ndarray
    c_sca_um2: np.ndarray
    mu_s_um_inv: np.ndarray
    r_eff_um: np.ndarray
    tt_params: np.ndarray  # shape (N_lam, 5): [gf, gb, alpha_f, alpha_b, C]
    fit_log_rmse: np.ndarray


@njit(cache=True)
def _gegenbauer_pdf_sr(mu: float, g: float, alpha: float) -> float:
    """Single-term Gegenbauer kernel normalized over 4*pi steradians (1/sr)."""
    if abs(g) < 1e-6:
        return 1.0 / (4.0 * math.pi)
    if abs(alpha) < 1e-5:
        # Zero is the HG override sentinel
        denom = 1.0 + g * g - 2.0 * g * mu
        return (1.0 - g * g) / (4.0 * math.pi * denom * math.sqrt(denom))
    # Numerically stable normalization: 1/K = (pi/(alpha*g)) * ((1-g)^(-2a) - (1+g)^(-2a))
    one_m = max(1.0 - g, 1e-7)
    one_p = 1.0 + g
    inv_term = one_m ** (-2.0 * alpha) - one_p ** (-2.0 * alpha)
    # Negative alpha gives a negative numerator and denominator.
    if inv_term == 0.0:
        return 1.0 / (4.0 * math.pi)
    k = (alpha * g) / (math.pi * inv_term)
    base = max(1.0 + g * g - 2.0 * g * mu, 1e-12)
    return k * (base ** (-(alpha + 1.0)))


@njit(cache=True)
def tt_pdf_sr(
    mu: float,
    gf: float,
    gb: float,
    alpha_f: float,
    alpha_b: float,
    c_mix: float,
) -> float:
    """Two-Term Gegenbauer scattering phase function normalized over 4*pi sr (1/sr)."""
    ff = _gegenbauer_pdf_sr(mu, gf, alpha_f)
    fb = _gegenbauer_pdf_sr(-mu, gb, alpha_b)
    return c_mix * ff + (1.0 - c_mix) * fb


@njit(cache=True)
def _sample_gegenbauer_mu(u: float, g: float, alpha: float) -> float:
    """Inverse-CDF sample of cos(theta) in [-1, 1] from single Gegenbauer kernel."""
    if abs(g) < 1e-6:
        return 2.0 * u - 1.0
    if abs(alpha) < 1e-5:
        # Henyey-Greenstein exact inverse CDF
        s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u)
        mu = (1.0 + g * g - s * s) / (2.0 * g)
    else:
        one_m = max(1.0 - g, 1e-7)
        one_p = 1.0 + g
        q2 = one_m ** (-2.0 * alpha)
        q3 = one_p ** (-2.0 * alpha)
        mix = u * q2 + (1.0 - u) * q3
        mu = (1.0 + g * g - (mix ** (-1.0 / alpha))) / (2.0 * g)
    if mu > 1.0 - 1e-12:
        return 1.0 - 1e-12
    if mu < -1.0 + 1e-12:
        return -1.0 + 1e-12
    return mu


@njit(cache=True)
def tt_sample_cos_theta(
    u1: float,
    u2: float,
    gf: float,
    gb: float,
    alpha_f: float,
    alpha_b: float,
    c_mix: float,
) -> float:
    """Sample cos(theta) in [-1, 1] from the Two-Term Gegenbauer phase function."""
    if u1 <= c_mix:
        return _sample_gegenbauer_mu(u2, gf, alpha_f)
    return -_sample_gegenbauer_mu(u2, gb, alpha_b)


def _tt_pdf_array(
    mu: np.ndarray,
    gf: float,
    gb: float,
    alpha_f: float,
    alpha_b: float,
    c_mix: float,
) -> np.ndarray:
    """Vectorized normalized TT phase function (1/sr) for curve fitting."""
    def _term(x: np.ndarray, g: float, a: float) -> np.ndarray:
        if g < 1e-6:
            return np.full_like(x, 1.0 / (4.0 * np.pi))
        if abs(a) < 1e-5:
            denom = 1.0 + g * g - 2.0 * g * x
            return (1.0 - g * g) / (4.0 * np.pi * (denom ** 1.5))
        one_m = max(1.0 - g, 1e-7)
        one_p = 1.0 + g
        # Use log-space ratio when exponents are large to avoid overflow
        if 2.0 * a * math.log(one_p / one_m) > 500.0:
            # Dominant term is one_m^(-2a)
            k = (a * g) / math.pi * (one_m ** (2.0 * a))
        else:
            k = (a * g) / (math.pi * (one_m ** (-2.0 * a) - one_p ** (-2.0 * a)))
        base = np.maximum(1.0 + g * g - 2.0 * g * x, 1e-12)
        return k * (base ** (-(a + 1.0)))

    return np.maximum(c_mix * _term(mu, gf, alpha_f) + (1.0 - c_mix) * _term(-mu, gb, alpha_b), 1e-30)


def fit_tt_phase_function(
    mu: np.ndarray,
    mie_pdf_sr: np.ndarray,
    g_hint: float = 0.85,
    x0: np.ndarray | None = None,
) -> tuple[TTParams, float]:
    """Fit 5-parameter TT phase function to exact Mie PDF in log space."""
    eps = 1e-6
    y_target = np.log10(np.maximum(mie_pdf_sr, 1e-15))
    # Emphasize backscattering lobe (mu < 0) crucial for OCT backscatter accuracy
    weights = np.where(mu < 0.0, 2.0 + 3.0 * np.abs(mu), 1.0)

    if x0 is None:
        g_init = float(np.clip(g_hint, 0.05, 0.96))
        x0 = np.array([g_init, 0.35, 0.8, 0.5, 0.97], dtype=np.float64)

    lb = np.array([eps, eps, -0.45, -0.45, 0.0], dtype=np.float64)
    ub = np.array([0.995, 0.995, 8.0, 8.0, 1.0], dtype=np.float64)
    x0 = np.clip(x0, lb + 1e-4, ub - 1e-4)

    def residuals(p: np.ndarray) -> np.ndarray:
        pred = _tt_pdf_array(mu, p[0], p[1], p[2], p[3], p[4])
        return weights * (np.log10(pred) - y_target)

    from scipy.optimize import least_squares

    res = least_squares(residuals, x0, bounds=(lb, ub), method="trf", max_nfev=250)
    p = res.x
    raw_err = np.log10(_tt_pdf_array(mu, p[0], p[1], p[2], p[3], p[4])) - y_target
    rmse = float(np.sqrt(np.mean(raw_err**2)))
    return TTParams(float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])), rmse


def hg_tt_params(g: float) -> np.ndarray:
    """Exact Henyey-Greenstein representation using the zero-alpha sentinel."""
    g = float(np.clip(g, -0.99, 0.99))
    if g >= 0.0:
        return np.array([g, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return np.array([0.0, -g, 0.0, 0.0, 0.0], dtype=np.float64)


def _cache_key(
    diameter_um: float,
    n_particle: float,
    n_medium: float,
    wavelengths_um: np.ndarray,
    n_angles: int,
) -> str:
    # Version 2 uses absolute particle index in efficiencies(). Include
    # the interior samples too, so nonuniform wavelength grids cannot alias.
    key = hashlib.sha256(f"v2|{diameter_um}|{n_particle}|{n_medium}|{n_angles}|".encode())
    key.update(np.asarray(wavelengths_um, dtype="<f8").tobytes())
    return key.hexdigest()[:20]


def compute_mie_properties(
    diameter_um: float,
    n_particle: float,
    n_medium: float,
    number_density_um3: float,
    wavelengths_um: np.ndarray,
    *,
    n_angles: int = 361,
    mu_s_override_um_inv: float | None = None,
    g_override: float | None = None,
    use_cache: bool = True,
) -> MieProperties:
    """Compute wavelength-dependent Mie cross-sections and fitted TT phase parameters.

    All length inputs and outputs are strictly in micrometers (um) and 1/um.
    """
    wl = np.asarray(wavelengths_um, dtype=np.float64)
    n_wl = len(wl)

    # Pure HG override skips expensive Mie angular fitting when user requests fixed mu_s & g
    if mu_s_override_um_inv is not None and g_override is not None:
        mu_s = np.full(n_wl, mu_s_override_um_inv, dtype=np.float64)
        c_sca = mu_s / number_density_um3 if number_density_um3 > 0.0 else np.zeros_like(mu_s)
        geom_area = math.pi * (0.5 * diameter_um) ** 2
        q_sca = c_sca / geom_area
        r_eff = np.sqrt(np.maximum(q_sca, 0.0)) * (0.5 * diameter_um)
        tt = np.tile(hg_tt_params(g_override), (n_wl, 1))
        return MieProperties(
            wavelengths_um=wl,
            q_sca=q_sca,
            q_ext=q_sca,
            q_back=np.zeros(n_wl, dtype=np.float64),
            g=np.full(n_wl, g_override, dtype=np.float64),
            c_sca_um2=c_sca,
            mu_s_um_inv=mu_s,
            r_eff_um=r_eff,
            tt_params=tt,
            fit_log_rmse=np.zeros(n_wl, dtype=np.float64),
        )

    cache_file = CACHE_DIR / f"{_cache_key(diameter_um, n_particle, n_medium, wl, n_angles)}.npz"
    if use_cache and cache_file.exists():
        data = np.load(cache_file)
        q_sca = data["q_sca"]
        q_ext = data["q_ext"]
        q_back = data["q_back"]
        g = data["g"]
        tt = data["tt_params"]
        fit_rmse = data["fit_log_rmse"]
    else:
        import miepython

        m = n_particle / n_medium
        angles = np.linspace(0.0, math.pi, n_angles)
        mu = np.cos(angles)
        q_sca = np.empty(n_wl, dtype=np.float64)
        q_ext = np.empty(n_wl, dtype=np.float64)
        q_back = np.empty(n_wl, dtype=np.float64)
        g = np.empty(n_wl, dtype=np.float64)
        tt = np.empty((n_wl, 5), dtype=np.float64)
        fit_rmse = np.empty(n_wl, dtype=np.float64)

        x_prev = None
        for i, lam_um in enumerate(wl):
            # efficiencies divides by n_env internally. The angular API below expects a relative index.
            qe, qs, qb, gi = miepython.efficiencies(n_particle, diameter_um, lam_um, n_env=n_medium)
            q_ext[i] = float(qe)
            q_sca[i] = float(qs)
            q_back[i] = float(qb)
            g[i] = float(gi)
            x_size = math.pi * diameter_um * n_medium / lam_um
            # miepython norm='one' normalizes integral over 4*pi steradians to 1.0 (units: 1/sr)
            pdf_sr = miepython.i_unpolarized(m, x_size, mu, norm="one")
            params, rmse = fit_tt_phase_function(mu, pdf_sr, g_hint=float(gi), x0=x_prev)
            tt[i] = params.as_array()
            fit_rmse[i] = rmse
            x_prev = tt[i]

        if use_cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez(
                cache_file,
                q_sca=q_sca,
                q_ext=q_ext,
                q_back=q_back,
                g=g,
                tt_params=tt,
                fit_log_rmse=fit_rmse,
            )

    geom_area = math.pi * (0.5 * diameter_um) ** 2
    c_sca = q_sca * geom_area
    if mu_s_override_um_inv is not None:
        mu_s = np.full(n_wl, mu_s_override_um_inv, dtype=np.float64)
        c_sca_eff = mu_s / number_density_um3 if number_density_um3 > 0.0 else np.zeros_like(mu_s)
        r_eff = np.sqrt(np.maximum(c_sca_eff / math.pi, 0.0))
    else:
        mu_s = c_sca * number_density_um3
        r_eff = np.sqrt(np.maximum(q_sca, 0.0)) * (0.5 * diameter_um)

    if g_override is not None:
        g = np.full(n_wl, g_override, dtype=np.float64)
        tt = np.tile(hg_tt_params(g_override), (n_wl, 1))

    return MieProperties(
        wavelengths_um=wl,
        q_sca=q_sca,
        q_ext=q_ext,
        q_back=q_back,
        g=g,
        c_sca_um2=c_sca,
        mu_s_um_inv=mu_s,
        r_eff_um=r_eff,
        tt_params=tt,
        fit_log_rmse=fit_rmse,
    )
