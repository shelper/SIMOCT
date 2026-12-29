"""Pure, Qt-free state helpers and data-projection math for the Quad-View."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from octsim.gui.volume3d import DOPPLER_CMAP, LABEL_CMAP

if TYPE_CHECKING:
    from octsim.optics.spectrum import SpectrumGrid
    from octsim.phantom.scene import PhantomPreview
    from octsim.simulation import SimulationResult

SIM_SIGNAL_OPTIONS = [
    "Intensity (dB)",
    "Intensity (linear)",
    "Doppler",
    "Intensity / Doppler Overlay",
]
PHANTOM_SIGNAL_OPTIONS = [
    "Tissue Labels",
    "Axial Velocity (vz)",
    "Flow Speed (|v|)",
    "Heterogeneity",
]
CSCAN_MODES = ["Depth Section (z)", "MIP (ROI z)", "AIP (ROI z)"]
QUAD_KEYS = ("a", "b", "c", "3d")


def axis_span(axis: np.ndarray) -> tuple[float, float]:
    """Return ``(lo, hi)`` span for a 1D coordinate axis, guaranteeing ``hi > lo``."""
    if len(axis) == 0:
        return (0.0, 1.0)
    lo = float(np.min(axis))
    hi = float(np.max(axis))
    if hi <= lo:
        hi = lo + 1.0
    return (lo, hi)


def effective_tissue_index(result: SimulationResult, phantom: PhantomPreview | None = None) -> float:
    """Estimate mean tissue refractive index to convert OCT OPL depth to physical depth."""
    if phantom is not None:
        tissue_mask = phantom.labels > 0
        if np.any(tissue_mask):
            n_vol = phantom.materials.n_medium[phantom.labels]
            return max(1.0, float(np.mean(n_vol[tissue_mask])))
    layers = result.config.tissue.layers
    if layers:
        total_t = sum(float(layer.thickness_um) for layer in layers)
        if total_t > 0.0:
            n_avg = sum(float(layer.n_medium) * float(layer.thickness_um) for layer in layers) / total_t
            return max(1.0, n_avg)
    return max(1.0, float(result.config.tissue.n_background))


def sim_physical_z_um(result: SimulationResult, phantom: PhantomPreview | None = None) -> np.ndarray:
    """Convert simulated OCT optical-path depth axis ``z_opl_um`` to physical depth (µm)."""
    n_eff = effective_tissue_index(result, phantom)
    if phantom is not None and phantom.z_origin_um:
        exterior = phantom.z_origin_um * phantom.materials.n_medium[0]
        return np.where(
            result.z_opl_um < exterior,
            result.z_opl_um / phantom.materials.n_medium[0],
            phantom.z_origin_um + (result.z_opl_um - exterior) / n_eff,
        )
    return result.z_opl_um / n_eff


def roi_index_slice(
    axis: np.ndarray,
    bounds: tuple[float, float] | None,
    min_len: int = 1,
) -> tuple[int, int]:
    """Convert physical ``(lo, hi)`` ROI bounds to a half-open index slice ``(i0, i1)``."""
    n = len(axis)
    if n == 0:
        return (0, 0)
    if bounds is None or n <= 1:
        return (0, n)
    lo, hi = min(bounds[0], bounds[1]), max(bounds[0], bounds[1])
    idx = np.where((axis >= lo - 1e-9) & (axis <= hi + 1e-9))[0]
    if idx.size == 0:
        mid = int(np.argmin(np.abs(axis - 0.5 * (lo + hi))))
        i0, i1 = mid, mid + 1
    else:
        i0, i1 = int(idx[0]), int(idx[-1]) + 1
    need = min(max(1, min_len), n)
    if i1 - i0 < need:
        center = (i0 + i1) // 2
        i0 = max(0, center - need // 2)
        i1 = min(n, i0 + need)
        i0 = max(0, i1 - need)
    return (i0, i1)


def project_cscan(
    vol: np.ndarray,
    z_axis: np.ndarray,
    iz: int,
    mode: int,
    roi_z: tuple[float, float] | None,
    *,
    signed: bool = False,
) -> np.ndarray:
    """Extract a 2D en-face C-scan ``(Ny, Nx)`` by section (0), MIP (1), or AIP (2)."""
    iz_c = int(np.clip(iz, 0, max(vol.shape[0] - 1, 0)))
    if mode == 0:
        return vol[iz_c, :, :]
    z0, z1 = roi_index_slice(z_axis, roi_z, min_len=1)
    slab = vol[z0:z1, :, :]
    if mode == 1:
        if signed:
            idx = np.argmax(np.abs(slab), axis=0)
            return np.take_along_axis(slab, idx[None, :, :], axis=0)[0]
        return np.max(slab, axis=0)
    return np.mean(slab, axis=0)


def compute_preview_interferogram(
    phantom: PhantomPreview,
    spec: SpectrumGrid,
    ix: int,
    iy: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a fast 1D spectral interferogram preview from one phantom column."""
    lbl = phantom.labels[:, iy, ix]
    n_col = phantom.materials.n_medium[lbl] + phantom.dn_field[:, iy, ix]
    mu_s = np.maximum(phantom.materials.mu_s_um_inv[lbl], 0.0)
    mu_t = mu_s + np.maximum(phantom.materials.mu_a_um_inv[lbl], 0.0)
    dz = float(phantom.voxel_size_um[0])
    opl = phantom.z_origin_um * phantom.materials.n_medium[0] + np.cumsum(n_col) * dz
    att = np.exp(-np.cumsum(mu_t) * dz)
    dn = np.diff(n_col, prepend=n_col[0]) / np.maximum(2.0 * n_col, 1.0)
    phase = 1.7 * np.arange(len(lbl), dtype=np.float64) + 0.9 * ix + 1.3 * iy
    scat_complex = (
        0.025 * np.sqrt(mu_s * dz) * (1.0 + 0.35 * phantom.heterogeneity[:, iy, ix]) * np.exp(1j * phase)
    )
    ref = (dn + scat_complex) * att
    kernel = np.exp(-2j * np.outer(spec.k_rad_um, opl) + 1j * spec.disp_phase_rad[:, None])
    ig = (spec.s_k * np.real(kernel @ ref)).astype(np.float32)
    return spec.k_rad_um, ig


def extract_phantom_volume(
    phantom: PhantomPreview,
    signal_name: str,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float], bool, str | object, bool]:
    """Return ``(vol_zyx, pg_lut, levels, signed, pv_cmap, is_labels)`` from a 3D phantom."""
    from octsim.gui.widgets import diverging_doppler_lut, hot_lut, tissue_label_lut

    if signal_name in ("Axial Velocity (vz)", "Doppler"):
        vz = (phantom.velocity_um_s[2] * 1e-3).astype(np.float32)
        vmax = max(float(np.max(np.abs(vz))), 0.25)
        return vz, diverging_doppler_lut(), (-vmax, vmax), True, DOPPLER_CMAP, False
    if signal_name == "Flow Speed (|v|)":
        spd = (np.linalg.norm(phantom.velocity_um_s, axis=0) * 1e-3).astype(np.float32)
        vmax = max(float(np.max(spd)), 0.25)
        return spd, hot_lut(), (0.0, vmax), False, "inferno", False
    if signal_name == "Heterogeneity":
        return phantom.heterogeneity.astype(np.float32), diverging_doppler_lut(), (-2.5, 2.5), True, DOPPLER_CMAP, False
    return phantom.labels.astype(np.float32), tissue_label_lut(), (0.0, 255.0), False, LABEL_CMAP, True


def extract_sim_volume(
    result: SimulationResult,
    signal_name: str,
    flow_vol_byx: np.ndarray,
    flow_signed: bool,
    flow_vmin: float | None,
    flow_vmax: float,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float], bool, str | object]:
    """Return ``(vol_zyx, pg_lut, levels, signed, pv_cmap)`` from a simulated OCT result."""
    from octsim.gui.widgets import diverging_doppler_lut, gray_lut, hot_lut

    if signal_name in ("Intensity (dB)", "Intensity / Doppler Overlay"):
        return result.structure_db.transpose(1, 0, 2), gray_lut(), (-55.0, 0.0), False, "gray"
    if signal_name == "Intensity (linear)":
        amp = np.abs(result.complex_oct).astype(np.float32).transpose(1, 0, 2)
        hi = max(float(np.percentile(amp, 99.5)) if amp.size else 1.0, 1e-6)
        return amp, gray_lut(), (0.0, hi), False, "gray"
    if signal_name == "Doppler":
        fv = flow_vol_byx.transpose(1, 0, 2)
        if not flow_signed:
            lo = float(flow_vmin) if flow_vmin is not None else 0.0
            return fv, hot_lut(), (lo, flow_vmax), False, "inferno"
        return fv, diverging_doppler_lut(), (-flow_vmax, flow_vmax), True, DOPPLER_CMAP
    return result.structure_db.transpose(1, 0, 2), gray_lut(), (-55.0, 0.0), False, "gray"


def compute_coupled_ranges(
    source: str,
    bx: tuple[float, float] | list[float],
    bz: tuple[float, float] | list[float],
    cx: tuple[float, float] | list[float],
    cy: tuple[float, float] | list[float],
    az: tuple[float, float] | list[float],
    last_spans: tuple[float, float, float],
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Compute synchronized ``(x_rng, y_rng, z_rng)`` after one 2D view zooms/pans."""
    lx, ly, lz = last_spans

    def _pick_ratio(r1: float, r2: float) -> float:
        c1 = abs(r1 - 1.0) > 1e-3
        c2 = abs(r2 - 1.0) > 1e-3
        if c1 and c2:
            return float(np.sqrt(max(r1 * r2, 1e-8)))
        if c1:
            return r1
        if c2:
            return r2
        return 1.0

    def _scale_interval(rng: tuple[float, float] | list[float], factor: float) -> tuple[float, float]:
        center = 0.5 * (float(rng[0]) + float(rng[1]))
        half = 0.5 * max(float(rng[1]) - float(rng[0]), 1e-6) * factor
        return (center - half, center + half)

    if source == "b":
        nx_span = max(float(bx[1]) - float(bx[0]), 1e-6)
        nz_span = max(float(bz[1]) - float(bz[0]), 1e-6)
        r = _pick_ratio(nx_span / max(lx, 1e-6), nz_span / max(lz, 1e-6))
        new_y = _scale_interval(cy, r) if abs(r - 1.0) > 1e-3 else (float(cy[0]), float(cy[1]))
        return ((float(bx[0]), float(bx[1])), new_y, (float(bz[0]), float(bz[1])))

    if source == "c":
        nx_span = max(float(cx[1]) - float(cx[0]), 1e-6)
        ny_span = max(float(cy[1]) - float(cy[0]), 1e-6)
        r = _pick_ratio(nx_span / max(lx, 1e-6), ny_span / max(ly, 1e-6))
        new_z = _scale_interval(bz, r) if abs(r - 1.0) > 1e-3 else (float(bz[0]), float(bz[1]))
        return ((float(cx[0]), float(cx[1])), (float(cy[0]), float(cy[1])), new_z)

    if source == "a":
        nz_span = max(float(az[1]) - float(az[0]), 1e-6)
        rz = nz_span / max(lz, 1e-6)
        if abs(rz - 1.0) > 1e-3:
            new_x = _scale_interval(bx, rz)
            new_y = _scale_interval(cy, rz)
        else:
            new_x = (float(bx[0]), float(bx[1]))
            new_y = (float(cy[0]), float(cy[1]))
        return (new_x, new_y, (float(az[0]), float(az[1])))

    return ((float(bx[0]), float(bx[1])), (float(cy[0]), float(cy[1])), (float(bz[0]), float(bz[1])))
