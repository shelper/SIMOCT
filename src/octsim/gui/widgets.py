"""Reusable Qt widgets and pyqtgraph colormaps for the octsim GUI."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets as W
from PySide6.QtCore import Qt


def make_double_spin(
    value: float,
    lo: float,
    hi: float,
    step: float = 0.1,
    decimals: int = 2,
    suffix: str = "",
) -> W.QDoubleSpinBox:
    sb = W.QDoubleSpinBox()
    sb.setRange(lo, hi)
    sb.setDecimals(decimals)
    sb.setSingleStep(step)
    sb.setValue(value)
    if suffix:
        sb.setSuffix(suffix)
    return sb


def make_int_spin(value: int, lo: int, hi: int, step: int = 1, suffix: str = "") -> W.QSpinBox:
    sb = W.QSpinBox()
    sb.setRange(lo, hi)
    sb.setSingleStep(step)
    sb.setValue(value)
    if suffix:
        sb.setSuffix(suffix)
    return sb


def make_combo(items: list[str], current: str | None = None) -> W.QComboBox:
    cb = W.QComboBox()
    cb.addItems(items)
    if current is not None and current in items:
        cb.setCurrentText(current)
    return cb


def make_section(title: str) -> tuple[W.QGroupBox, W.QFormLayout]:
    box = W.QGroupBox(title)
    form = W.QFormLayout(box)
    form.setContentsMargins(8, 8, 8, 8)
    form.setSpacing(6)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    return box, form


def make_scrollable(inner: W.QWidget) -> W.QScrollArea:
    area = W.QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(W.QFrame.Shape.NoFrame)
    area.setWidget(inner)
    return area


def gray_lut(n: int = 256) -> np.ndarray:
    ramp = np.linspace(0, 255, n, dtype=np.uint8)
    return np.column_stack([ramp, ramp, ramp])


def diverging_doppler_lut(n: int = 256) -> np.ndarray:
    """Blue (negative / away) -> dark charcoal (0) -> Red (positive / toward)."""
    pos = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    colors = np.array(
        [
            [50, 140, 255],
            [18, 56, 130],
            [14, 20, 30],
            [155, 42, 32],
            [255, 110, 72],
        ],
        dtype=np.float64,
    )
    x = np.linspace(0.0, 1.0, n)
    lut = np.column_stack([np.interp(x, pos, colors[:, c]) for c in range(3)])
    return np.clip(lut, 0, 255).astype(np.uint8)


def hot_lut(n: int = 256) -> np.ndarray:
    cmap = pg.colormap.get("inferno")
    return cmap.getLookupTable(nPts=n, alpha=False)


def tissue_label_lut() -> np.ndarray:
    """Discrete color lookup table for tissue labels 0..255."""
    lut = np.zeros((256, 3), dtype=np.uint8)
    lut[0] = [14, 23, 35]      # background air
    lut[1] = [196, 154, 118]   # epidermis / layer 1
    lut[2] = [110, 145, 168]   # dermis / layer 2
    lut[3] = [142, 118, 172]   # layer 3
    lut[4] = [88, 168, 136]    # layer 4
    for i in range(5, 200):
        lut[i] = [80 + (i * 37) % 140, 100 + (i * 53) % 120, 120 + (i * 29) % 110]
    lut[200] = [235, 185, 92]  # vessel wall
    lut[201] = [225, 65, 65]   # blood lumen
    return lut


def compose_structure_flow_rgba(
    struct_db: np.ndarray,
    flow: np.ndarray,
    *,
    is_octa: bool = False,
    db_range: tuple[float, float] = (-55.0, 0.0),
    flow_vmax: float | None = None,
    flow_range: tuple[float, float] | None = None,
    flow_thresh_frac: float = 0.18,
    struct_floor_db: float = -45.0,
) -> np.ndarray:
    """Fuse grayscale OCT structure (dB) with thresholded colored Doppler/OCTA flow into uint8 RGBA."""
    s = np.asarray(struct_db, dtype=np.float32)
    f = np.asarray(flow, dtype=np.float32)
    lo, hi = float(db_range[0]), float(db_range[1])
    span = max(hi - lo, 1e-12)
    s_norm = np.clip((np.nan_to_num(s, nan=lo) - lo) / span, 0.0, 1.0)
    gray = (s_norm * 255.0).astype(np.float32)

    out_rgb = np.stack([gray, gray, gray], axis=-1)

    if flow_range is not None:
        flow_vmax = flow_range[1]
    if is_octa:
        low = flow_range[0] if flow_range is not None else 0.0
        high = float(flow_vmax) if flow_vmax is not None else 1.0
        f_mag = np.clip((np.nan_to_num(f, nan=low) - low) / max(high - low, 1e-12), 0.0, 1.0)
        lut = hot_lut(256).astype(np.float32)
        idx = np.clip((f_mag * 255.0).astype(np.int32), 0, 255)
        f_rgb = lut[idx]
    else:
        if flow_vmax is None:
            p99 = float(np.percentile(np.abs(np.nan_to_num(f, nan=0.0)), 99.5)) if f.size else 1.0
            vmax = max(p99, 0.25)
        else:
            vmax = max(float(flow_vmax), 1e-12)
        f_clean = np.clip(np.nan_to_num(f, nan=0.0), -vmax, vmax)
        f_mag = np.abs(f_clean) / vmax
        lut = diverging_doppler_lut(256).astype(np.float32)
        idx = np.clip((((f_clean / vmax) * 0.5 + 0.5) * 255.0).astype(np.int32), 0, 255)
        f_rgb = lut[idx]

    # Smooth ramp above threshold gated by structural SNR floor
    ramp = np.clip((f_mag - flow_thresh_frac) / max(1.0 - flow_thresh_frac, 1e-6), 0.0, 1.0)
    alpha = np.where(s > struct_floor_db, 0.88 * (ramp ** 0.65), 0.0)
    alpha = np.where(f_mag > flow_thresh_frac, alpha, 0.0)[..., None]

    blended = out_rgb * (1.0 - alpha) + f_rgb * alpha
    rgba = np.empty((*s.shape, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    rgba[..., 3] = 255
    return rgba
