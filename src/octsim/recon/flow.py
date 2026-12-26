"""Self-contained Doppler/OCTA flow preview estimators (PSM, PIM, DLS-PIM, OCTA, bulk motion correction).

Included purely so the simulator UI can inspect synthesized flow immediately.
Completely standalone with zero dependency on external repositories.
"""

from __future__ import annotations

import numpy as np
from scipy import fft, ndimage as nd

from octsim.config.schema import ReconConfig


def _robust_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Robust circular estimate of adjacent-line bulk phase increment (1D over columns)."""
    v = np.conj(a) * b
    mag = np.abs(v)
    scale = np.mean(mag, axis=0, keepdims=True)
    u = v / np.maximum(mag + 0.35 * scale, 1e-20)
    ph = np.sum(u, axis=0, keepdims=True)
    for _ in range(3):
        unit = ph / np.maximum(np.abs(ph), 1e-20)
        cos_d = (v.real * unit.real + v.imag * unit.imag) / np.maximum(mag, 1e-20)
        ph = np.sum(u / (1.0 + 5.0 * (1.0 - cos_d)), axis=0, keepdims=True)
    return np.angle(ph[0])


def _guard_cumsum(arr: np.ndarray, radius: int = 40, gap: int = 8) -> np.ndarray:
    n = arr.shape[0]
    idx = np.arange(n)
    c = np.concatenate([np.zeros_like(arr[:1]), np.cumsum(arr, axis=0)], axis=0)

    def win(r: int) -> np.ndarray:
        return c[np.minimum(idx + 1 + r, n)] - c[np.maximum(idx - r, 0)]

    return win(radius) - win(gap)


def correct_bulk_phase(
    complex_oct: np.ndarray,
    mode: str = "off",
    gap: int = 8,
    radius: int = 40,
    pull: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate and remove bulk axial phase drift between adjacent A-lines.

    Args:
        complex_oct: complex array of shape (N_z, N_x).
        mode: 'off', 'common', or 'guard'.

    Returns:
        (corrected_field, phase_increments)
    """
    x = np.asarray(complex_oct, dtype=np.complex128)
    if mode == "off" or x.shape[1] < 2:
        return x, np.zeros((1, max(x.shape[1] - 1, 0)), dtype=np.float64)

    phi = _robust_rotation(x[:, :-1], x[:, 1:])[None, :]
    if mode == "common":
        delta = phi
    elif mode == "guard":
        v = np.conj(x[:, :-1]) * x[:, 1:]
        mag = np.abs(v)
        rel = mag / np.maximum(mag + 0.35 * np.mean(mag, axis=0, keepdims=True), 1e-20)
        ph = np.angle(v * np.exp(-1j * phi))
        ww = rel / (1.0 + 5.0 * (1.0 - np.cos(ph)))
        bins = ww * np.exp(1j * ph)
        delta = phi + np.angle(_guard_cumsum(bins, radius=radius, gap=gap) + pull)
    else:
        raise ValueError(f"Unknown motion correction mode: {mode}")

    out = x.copy()
    out[:, 1:] *= np.exp(-1j * np.cumsum(delta, axis=1))
    return out, delta


def _odd_ramp_filter(field: np.ndarray, alpha: float) -> tuple[np.ndarray, float, float]:
    """Apply odd-symmetric frequency ramp H(w) = sign(w) * |w/pi|^alpha along lateral axis."""
    n = field.shape[1]
    freq = fft.fftfreq(n) * (2.0 * np.pi)
    if n % 2 == 0:
        freq[n // 2] = 0.0
    h = np.sign(freq) * ((np.abs(freq) / np.pi) ** alpha)
    h2 = h * h
    c0 = float(np.mean(h2))
    c1 = float(np.mean(h2 * np.cos(freq)))
    filtered = fft.ifft(fft.fft(field, axis=1) * h[None, :], axis=1)
    return filtered, c0, c1


def _smooth_2d(arr: np.ndarray, sz: float, sx: float) -> np.ndarray:
    out = arr
    if sx > 0.0:
        out = nd.gaussian_filter1d(out, sx, axis=1)
    if sz > 0.0:
        out = nd.gaussian_filter1d(out, sz, axis=0)
    return out


def _bg_median(arr: np.ndarray) -> np.ndarray:
    """Robust smooth local background estimate for moment-domain separation."""
    nz, nx = arr.shape
    wz = min(17, max(3, (nz // 8) | 1))
    wx = min(65, max(5, (nx // 4) | 1))
    med = nd.median_filter(arr.astype(np.float32), size=(wz, wx), mode="reflect")
    return nd.gaussian_filter(med, sigma=(1.2, 2.0)).astype(np.float64)


def _direction_vote(x: np.ndarray, y: np.ndarray, sz: float, sx: float, lag: int) -> np.ndarray:
    amp = _smooth_2d(np.abs(x), sz, sx)
    raw_sign = np.sign((y * np.conj(x)).real)
    voted = _smooth_2d(raw_sign * amp, sz, sx)
    return np.sign(0.5 * (voted[:, :-lag] + voted[:, lag:]))


def compute_psm_flow(
    complex_oct: np.ndarray,
    sigma_z: float = 2.0,
    sigma_x: float = 8.0,
    lag: int = 1,
) -> np.ndarray:
    """Classic Kasai phase-shift Doppler estimator arg(R_L) / L."""
    x = np.asarray(complex_oct, dtype=np.complex128)
    lag = max(1, min(lag, x.shape[1] - 1))
    rl = _smooth_2d(np.conj(x[:, :-lag]) * x[:, lag:], sigma_z, sigma_x)
    out = np.zeros(x.shape, dtype=np.float32)
    out[:, : x.shape[1] - lag] = (np.angle(rl) / float(lag)).astype(np.float32)
    return out


def compute_pim_flow(
    complex_oct: np.ndarray,
    sigma_z: float = 2.0,
    sigma_x: float = 8.0,
    alpha: float = 1.0,
    lag: int = 1,
) -> np.ndarray:
    """Optimized signed PIM estimator: s * pi * Re(sqrt(D_L / R_L))."""
    x = np.asarray(complex_oct, dtype=np.complex128)
    lag = max(1, min(lag, x.shape[1] - 1))
    y, _, _ = _odd_ramp_filter(x, alpha)
    rl = _smooth_2d(np.conj(x[:, :-lag]) * x[:, lag:], sigma_z, sigma_x)
    dl = _smooth_2d(np.conj(y[:, :-lag]) * y[:, lag:], sigma_z, sigma_x)
    vote = _direction_vote(x, y, sigma_z, sigma_x, lag)
    ratio = np.where(np.abs(rl) > 1e-18, dl / np.where(np.abs(rl) > 1e-18, rl, 1.0), 0.0 + 0.0j)
    val = vote * np.pi * np.real(np.sqrt(ratio))
    val = np.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0)
    out = np.zeros(x.shape, dtype=np.float32)
    out[:, : x.shape[1] - lag] = val.astype(np.float32)
    return out


def compute_dls_pim_flow(
    complex_oct: np.ndarray,
    sigma_z: float = 2.0,
    sigma_x: float = 8.0,
    alpha: float = 1.0,
    lags: tuple[int, ...] = (1, 2, 4),
    strength: float = 2.0,
    floor: float = 0.10,
) -> dict[str, np.ndarray]:
    """Lag-domain DLS-PIM with white-noise bias removal and multi-lag dynamic gating."""
    x = np.asarray(complex_oct, dtype=np.complex128)
    nz, nx = x.shape
    valid_lags = [L for L in lags if 1 <= L < nx - 2]
    if not valid_lags:
        valid_lags = [1]
    out_w = nx - max(valid_lags)
    if out_w < 4:
        zeros = np.zeros((nz, nx), dtype=np.float32)
        return dict(flow=zeros, magnitude=zeros, axial=zeros, transverse=zeros)

    pwr = np.abs(x) ** 2
    rs, ps = {}, {}
    for L in valid_lags:
        rs[L] = _smooth_2d(np.conj(x[:, :-L]) * x[:, L:], sigma_z, sigma_x)[:, :out_w]
        ps[L] = np.maximum(_smooth_2d(0.5 * (pwr[:, :-L] + pwr[:, L:]), sigma_z, sigma_x)[:, :out_w], 1e-20)

    r1 = rs[1] if 1 in rs else rs[valid_lags[0]]
    p1 = ps[1] if 1 in ps else ps[valid_lags[0]]

    if 1 in rs and 2 in rs:
        a1 = np.maximum(np.abs(rs[1]), 1e-20)
        a2 = np.maximum(np.abs(rs[2]), 1e-20)
        r0_ext = np.minimum(p1, (a1 * a1) / np.maximum(a2, 0.15 * a1))
        a_noise_raw = np.maximum(p1 - r0_ext, 0.0)
        a_noise = np.minimum(a_noise_raw, _bg_median(a_noise_raw))
    else:
        a_noise = np.zeros_like(p1)

    md_acc = np.zeros_like(p1, dtype=np.float64)
    z_sq = np.zeros_like(p1, dtype=np.float64)
    gam_acc = np.zeros_like(p1, dtype=np.float64)
    for L in valid_lags:
        r_l = rs[L] / ps[L]
        g_stat = _bg_median(r_l.real) + 1j * _bg_median(r_l.imag)
        dep = np.abs(r_l - g_stat) / np.maximum(np.abs(g_stat), 0.12)
        d_bg = _bg_median(dep)
        d_mad = 1.4826 * _bg_median(np.abs(dep - d_bg)) + 0.015
        r_d = dep - d_bg
        wp_d = 0.5 * (r_d + np.hypot(r_d, d_mad))
        z_l = wp_d / np.maximum(d_mad, 1e-6)
        md_acc += (wp_d / (wp_d + 0.35)) * (wp_d / (wp_d + strength * d_mad + 1e-12))
        z_sq += z_l * z_l
        dec_ex = np.maximum(
            np.log(np.maximum(np.abs(g_stat), 0.05) / np.maximum(np.abs(r_l), 0.05)), 0.0
        ) / float(L)
        gam_acc += dec_ex

    n_l = float(len(valid_lags))
    z_dls = np.sqrt(z_sq / n_l)
    md = np.clip(md_acc / n_l, 0.0, 1.0)
    c_dls = (z_dls**2) / (z_dls**2 + strength**2)
    md_gate = (md**2) / (md**2 + 0.10**2)
    dls_gate = 0.02 + 0.98 * c_dls * md_gate

    y, c0, c1 = _odd_ramp_filter(x, alpha)
    vote = _direction_vote(x, y, sigma_z, sigma_x, 1)[:, :out_w]
    e_raw = _smooth_2d(0.5 * (np.abs(y[:, :-1]) ** 2 + np.abs(y[:, 1:]) ** 2), sigma_z, sigma_x)[:, :out_w]
    d1_raw = _smooth_2d(np.conj(y[:, :-1]) * y[:, 1:], sigma_z, sigma_x)[:, :out_w]

    nw = 0.5
    e_cln = np.maximum(e_raw - nw * c0 * a_noise, 0.0)
    d1_cln = d1_raw - nw * c1 * a_noise
    p_cln = np.maximum(p1 - nw * a_noise, 1e-18)

    u = e_cln - d1_cln.real
    v = d1_cln.imag
    base = _bg_median(u)
    noise = 1.4826 * _bg_median(np.abs(u - base)) + 0.02 * base
    w = u - base
    v = v - _bg_median(v)
    fp = np.maximum(p_cln + floor * _bg_median(p_cln), 1e-18)
    wp = 0.5 * (w + np.hypot(w, noise))
    conf = wp / (wp + strength * noise + 1e-12)
    vn = 1.4826 * _bg_median(np.abs(v))
    vconf = v / (np.hypot(v, strength * vn) + 1e-12)
    mag_raw = np.sqrt(wp / (2.0 * fp) + (v**2) / (2.0 * fp * (wp + noise) + 1e-12)) * conf
    pim_mag = np.abs(mag_raw * vconf)

    non_static = np.clip((1.0 - np.abs(r1) / p1) / 0.005, 0.0, 1.0)
    gate = dls_gate * non_static
    mag = pim_mag * gate
    flow = vote * mag
    axial = np.angle(d1_cln) * np.clip(np.abs(d1_cln) / np.maximum(e_cln, 1e-18), 0.0, 1.0) * (c_dls**2) * md_gate * non_static
    transverse = np.sqrt(np.maximum(gam_acc / n_l, 0.0)) * (c_dls * md_gate * non_static)

    def _pad(a: np.ndarray) -> np.ndarray:
        full = np.zeros((nz, nx), dtype=np.float32)
        full[:, :out_w] = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return full

    return dict(flow=_pad(flow), magnitude=_pad(mag), axial=_pad(axial), transverse=_pad(transverse))


def compute_octa_decorrelation(
    complex_oct_stack: np.ndarray,
    kernel_size: int = 5,
) -> np.ndarray:
    """Vectorized sliding-window Pearson correlation-mapping OCTA (100x faster than lookImage.m).

    Works on either a repeated B-scan stack (N_b, N_z, N_x) or a single B-scan (N_z, N_x)
    (in which case it compares adjacent A-lines as a fallback preview).
    """
    arr = np.asarray(complex_oct_stack)
    if arr.ndim == 2:
        amp = np.abs(arr).astype(np.float64)
        pairs = [(amp[:, :-1], amp[:, 1:])]
        target_shape = arr.shape
    elif arr.ndim == 3 and arr.shape[0] >= 2:
        amp = np.abs(arr).astype(np.float64)
        pairs = [(amp[k], amp[k + 1]) for k in range(arr.shape[0] - 1)]
        target_shape = arr.shape[1:]
    else:
        amp = np.abs(arr[0] if arr.ndim == 3 else arr).astype(np.float64)
        pairs = [(amp[:, :-1], amp[:, 1:])]
        target_shape = amp.shape

    k = max(3, int(kernel_size) | 1)
    corr_acc = np.zeros_like(pairs[0][0], dtype=np.float64)
    for ia, ib in pairs:
        ma = nd.uniform_filter(ia, size=k, mode="nearest")
        mb = nd.uniform_filter(ib, size=k, mode="nearest")
        mab = nd.uniform_filter(ia * ib, size=k, mode="nearest")
        va = np.maximum(nd.uniform_filter(ia * ia, size=k, mode="nearest") - ma * ma, 0.0)
        vb = np.maximum(nd.uniform_filter(ib * ib, size=k, mode="nearest") - mb * mb, 0.0)
        denom = np.sqrt(va * vb)
        r = np.where(denom > 1e-18, (mab - ma * mb) / np.maximum(denom, 1e-18), 1.0)
        corr_acc += np.clip(np.abs(r), 0.0, 1.0)

    decor = 1.0 - corr_acc / len(pairs)
    out = np.zeros(target_shape, dtype=np.float32)
    out[:, : decor.shape[1]] = np.clip(decor, 0.0, 1.0).astype(np.float32)
    return out


def compute_flow_preview(
    complex_oct: np.ndarray,
    recon_cfg: ReconConfig,
) -> np.ndarray:
    """Compute selected flow preview map from 2D or 3D complex OCT data."""
    if recon_cfg.flow_method == "octa":
        if complex_oct.ndim == 3 and complex_oct.shape[0] >= 2:
            corrected = np.stack(
                [correct_bulk_phase(complex_oct[i], recon_cfg.motion_corr)[0] for i in range(complex_oct.shape[0])],
                axis=0,
            )
            return compute_octa_decorrelation(corrected, kernel_size=recon_cfg.octa_kernel)
        c2d = complex_oct[0] if complex_oct.ndim == 3 else complex_oct
        corr, _ = correct_bulk_phase(c2d, recon_cfg.motion_corr)
        return compute_octa_decorrelation(corr, kernel_size=recon_cfg.octa_kernel)

    c2d = complex_oct[0] if complex_oct.ndim == 3 else complex_oct
    corr, _ = correct_bulk_phase(c2d, recon_cfg.motion_corr)
    if recon_cfg.flow_method == "psm":
        return compute_psm_flow(corr, recon_cfg.pim_sigma_z, recon_cfg.pim_sigma_x, recon_cfg.pim_lag)
    if recon_cfg.flow_method == "pim":
        return compute_pim_flow(
            corr, recon_cfg.pim_sigma_z, recon_cfg.pim_sigma_x, recon_cfg.pim_alpha, recon_cfg.pim_lag
        )
    if recon_cfg.flow_method == "dls_pim":
        return compute_dls_pim_flow(
            corr, recon_cfg.pim_sigma_z, recon_cfg.pim_sigma_x, recon_cfg.pim_alpha
        )["flow"]
    raise ValueError(f"Unknown flow_method: {recon_cfg.flow_method}")
