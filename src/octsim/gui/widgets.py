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
