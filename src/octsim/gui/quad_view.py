"""Synchronized maximizable 2x2 Quad-View: A-Scan, B-Scan, C-Scan, and PyVista 3D Volume."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets as W
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut

from octsim.gui.volume3d import (
    COLOR_A,
    COLOR_B,
    COLOR_C,
    DOPPLER_CMAP,
    LABEL_CMAP,
    RENDER_MODES as VOL3D_MODES,
    EmbeddedBScan,
    PyVistaVolume3DWidget,
)
from octsim.gui.widgets import (
    compose_structure_flow_rgba,
    diverging_doppler_lut,
    gray_lut,
    hot_lut,
    tissue_label_lut,
)
from octsim.io.dataset import SimulationResult
from octsim.phantom.scene import Phantom3D

CANONICAL_SIGNALS = [
    "Intensity (dB)",
    "Phase (rad)",
    "Doppler / Flow",
    "Structure + Flow Overlay",
    "Ground Truth",
]
ASCAN_OPTIONS = [
    "Intensity (dB)",
    "Interferogram I(k)",
    "Phase (rad)",
    "Doppler / Flow",
    "Structure + Flow Overlay",
    "Ground Truth",
]
BSCAN_OPTIONS = [
    "Intensity (dB)",
    "Phase (rad)",
    "Doppler / Flow",
    "Structure + Flow Overlay",
    "Ground Truth",
    "Interferogram I(k, x)",
    "SS Intensity (dB)",
    "MS Intensity (dB)",
    "Phantom Labels",
]
CSCAN_OPTIONS = [
    "Intensity (dB)",
    "Phase (rad)",
    "Doppler / Flow",
    "Structure + Flow Overlay",
    "Ground Truth",
    "Phantom Labels",
]
CSCAN_MODES = ["Depth Section (z)", "MIP (Slab)", "AIP (Slab)"]
VOL3D_OPTIONS = [
    "Intensity (dB)",
    "Phase (rad)",
    "Doppler / Flow",
    "Structure + Flow Overlay",
    "Ground Truth",
    "Phantom 3D",
]


class _QuadHeader(W.QWidget):
    """Quadrant header bar supporting double-click to toggle maximize/restore."""

    double_clicked = Signal()

    def __init__(self, title: str, max_btn: W.QPushButton, *widgets: W.QWidget) -> None:
        super().__init__()
        self.setStyleSheet("background:#1c2939; border-bottom:1px solid #2b3d54;")
        lay = W.QHBoxLayout(self)
        lay.setContentsMargins(6, 3, 4, 3)
        lay.setSpacing(6)
        lbl = W.QLabel(f"<b>{title}</b>")
        lbl.setStyleSheet("color:#56d9c3; border:none;")
        lay.addWidget(lbl)
        lay.addStretch(1)
        for w in widgets:
            lay.addWidget(w)
        lay.addWidget(max_btn)

    def mouseDoubleClickEvent(self, event) -> None:
        self.double_clicked.emit()
        super().mouseDoubleClickEvent(event)


def _wrap_quad(header: W.QWidget, body: W.QWidget) -> W.QFrame:
    frame = W.QFrame()
    frame.setFrameShape(W.QFrame.Shape.StyledPanel)
    frame.setStyleSheet("QFrame { border:1px solid #2b3d54; background:#0e1723; }")
    lay = W.QVBoxLayout(frame)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    lay.addWidget(header)
    lay.addWidget(body, 1)
    return frame


def _make_max_button(tooltip: str = "Maximize / Restore quadrant (Esc)") -> W.QPushButton:
    btn = W.QPushButton("⛶")
    btn.setCheckable(True)
    btn.setFixedSize(24, 22)
    btn.setToolTip(tooltip)
    btn.setStyleSheet("QPushButton { padding:0; font-size:13px; border:1px solid #354a64; }")
    return btn


class QuadViewWidget(W.QWidget):
    """Unified 2x2 quad-view with signal sync, Structure+Flow fusion, PyVista 3D, and maximize/restore."""

    flow_settings_changed = Signal(str, str)  # (flow_method, motion_corr)

    def __init__(self, parent: W.QWidget | None = None) -> None:
        super().__init__(parent)
        self._phantom: Phantom3D | None = None
        self._result: SimulationResult | None = None
        self._syncing = False

        # Current crosshair indices inside active 3D coordinate system (phantom when N_y=1, else OCT)
        self._ix = 0
        self._iy = 0
        self._iz = 0

        # Maximize/restore layout state
        self._maximized_key: str | None = None
        self._saved_v_sizes: list[int] | None = None
        self._saved_top_sizes: list[int] | None = None
        self._saved_bot_sizes: list[int] | None = None

        root = W.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        # --- Top Global Sync Strip (clean: no duplicate Y/Z sliders!) ---
        strip = W.QWidget()
        strip.setStyleSheet("background:#15202d; border:1px solid #2b3d54; border-radius:4px;")
        sl = W.QHBoxLayout(strip)
        sl.setContentsMargins(8, 4, 8, 4)
        sl.setSpacing(8)

        self.sync_check = W.QCheckBox("Sync Signal")
        self.sync_check.setChecked(True)
        self.global_signal = W.QComboBox()
        self.global_signal.addItems(CANONICAL_SIGNALS)
        self.global_signal.currentTextChanged.connect(self._on_global_signal)

        self.flow_method_combo = W.QComboBox()
        self.flow_method_combo.addItems(["pim", "dls_pim", "psm", "octa"])
        self.flow_method_combo.currentTextChanged.connect(self._emit_flow_settings)

        self.motion_corr_combo = W.QComboBox()
        self.motion_corr_combo.addItems(["off", "common", "guard"])
        self.motion_corr_combo.currentTextChanged.connect(self._emit_flow_settings)

        self.coord_label = W.QLabel("x=0 µm  y=0 µm  z=0 µm")
        self.coord_label.setStyleSheet("color:#9bd8ce; font-family:monospace;")

        sl.addWidget(self.sync_check)
        sl.addWidget(self.global_signal)
        sl.addSpacing(8)
        sl.addWidget(W.QLabel("Flow:"))
        sl.addWidget(self.flow_method_combo)
        sl.addWidget(W.QLabel("Motion:"))
        sl.addWidget(self.motion_corr_combo)
        sl.addStretch(1)
        sl.addWidget(self.coord_label)
        root.addWidget(strip)

        # --- Quadrant A: A-Scan (Top-Left) ---
        self.ascan_combo = W.QComboBox()
        self.ascan_combo.addItems(ASCAN_OPTIONS)
        self.ascan_combo.currentTextChanged.connect(lambda txt: self._on_view_signal("a", txt))
        self.p_ascan = pg.PlotWidget()
        self.p_ascan.setLabel("bottom", "Depth z", units="µm")
        self.p_ascan.showGrid(x=True, y=True, alpha=0.22)
        self.ascan_curve = self.p_ascan.plot(pen=pg.mkPen(COLOR_B, width=1.4))
        self.ascan_overlay_curve = self.p_ascan.plot(pen=pg.mkPen(COLOR_A, width=1.3))
        self.ascan_overlay_curve.setVisible(False)
        self.ascan_zline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(COLOR_C, width=1.0, style=Qt.PenStyle.DashLine))
        self.p_ascan.addItem(self.ascan_zline)
        self._btn_max_a = _make_max_button()
        hdr_a = _QuadHeader("A-Scan", self._btn_max_a, self.ascan_combo)
        self.q_ascan = _wrap_quad(hdr_a, self.p_ascan)

        # --- Quadrant B: B-Scan X-Z (Top-Right) ---
        self.bscan_combo = W.QComboBox()
        self.bscan_combo.addItems(BSCAN_OPTIONS)
        self.bscan_combo.currentTextChanged.connect(lambda txt: self._on_view_signal("b", txt))
        self.p_bscan = pg.PlotWidget()
        self.p_bscan.setLabel("bottom", "x", units="µm")
        self.p_bscan.setLabel("left", "Depth z", units="µm")
        self.p_bscan.invertY(True)
        self.img_bscan = pg.ImageItem()
        self.p_bscan.addItem(self.img_bscan)
        self.bscan_vline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(COLOR_A, width=1.0, style=Qt.PenStyle.DashLine))
        self.bscan_hline = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen(COLOR_C, width=1.0, style=Qt.PenStyle.DashLine))
        self.p_bscan.addItem(self.bscan_vline)
        self.p_bscan.addItem(self.bscan_hline)
        self.p_bscan.scene().sigMouseClicked.connect(self._on_bscan_clicked)
        self._btn_max_b = _make_max_button()
        hdr_b = _QuadHeader("B-Scan (X–Z)", self._btn_max_b, self.bscan_combo)
        self.q_bscan = _wrap_quad(hdr_b, self.p_bscan)

        # --- Quadrant C: C-Scan X-Y (Bottom-Left) ---
        self.cscan_combo = W.QComboBox()
        self.cscan_combo.addItems(CSCAN_OPTIONS)
        self.cscan_combo.currentTextChanged.connect(lambda txt: self._on_view_signal("c", txt))
        self.cscan_mode = W.QComboBox()
        self.cscan_mode.addItems(CSCAN_MODES)
        self.cscan_mode.currentIndexChanged.connect(self._render_cscan)
        self.cscan_slab = W.QSpinBox()
        self.cscan_slab.setRange(1, 200)
        self.cscan_slab.setValue(25)
        self.cscan_slab.setPrefix("±")
        self.cscan_slab.setSuffix(" px")
        self.cscan_slab.setFixedWidth(72)
        self.cscan_slab.valueChanged.connect(self._render_cscan)
        self.p_cscan = pg.PlotWidget()
        self.p_cscan.setLabel("bottom", "x", units="µm")
        self.p_cscan.setLabel("left", "y", units="µm")
        self.img_cscan = pg.ImageItem()
        self.p_cscan.addItem(self.img_cscan)
        self.cscan_vline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(COLOR_A, width=1.0, style=Qt.PenStyle.DashLine))
        self.cscan_hline = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen(COLOR_B, width=1.2, style=Qt.PenStyle.DashLine))
        self.p_cscan.addItem(self.cscan_vline)
        self.p_cscan.addItem(self.cscan_hline)
        self.p_cscan.scene().sigMouseClicked.connect(self._on_cscan_clicked)
        self._btn_max_c = _make_max_button()
        hdr_c = _QuadHeader("C-Scan (X–Y)", self._btn_max_c, self.cscan_combo, self.cscan_mode, self.cscan_slab)
        self.q_cscan = _wrap_quad(hdr_c, self.p_cscan)

        # --- Quadrant 3D: PyVista Classical OCT 3D View (Bottom-Right) ---
        self.vol3d_combo = W.QComboBox()
        self.vol3d_combo.addItems(VOL3D_OPTIONS)
        self.vol3d_combo.currentTextChanged.connect(lambda txt: self._on_view_signal("3d", txt))
        self.vol3d_mode = W.QComboBox()
        self.vol3d_mode.addItems(VOL3D_MODES)
        self.vol3d_mode.currentIndexChanged.connect(self._on_vol3d_mode)
        self.vol3d_widget = PyVistaVolume3DWidget()
        self.vol3d_widget.slice_changed.connect(self._on_3d_slice_changed)
        self._btn_max_3d = _make_max_button()
        hdr_3d = _QuadHeader("3D View (PyVista)", self._btn_max_3d, self.vol3d_combo, self.vol3d_mode)
        self.q_3d = _wrap_quad(hdr_3d, self.vol3d_widget)

        # Wire maximize / restore buttons + header double-clicks + Esc shortcut
        self._quads: dict[str, tuple[W.QFrame, W.QPushButton]] = {
            "a": (self.q_ascan, self._btn_max_a),
            "b": (self.q_bscan, self._btn_max_b),
            "c": (self.q_cscan, self._btn_max_c),
            "3d": (self.q_3d, self._btn_max_3d),
        }
        for key, (hdr, btn) in (
            ("a", (hdr_a, self._btn_max_a)),
            ("b", (hdr_b, self._btn_max_b)),
            ("c", (hdr_c, self._btn_max_c)),
            ("3d", (hdr_3d, self._btn_max_3d)),
        ):
            btn.clicked.connect(lambda _=False, k=key: self.toggle_maximize(k))
            hdr.double_clicked.connect(lambda k=key: self.toggle_maximize(k))

        self._esc_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._esc_shortcut.activated.connect(self.restore_quad_layout)

        # --- 2x2 Resizable Splitters ---
        self.top_split = W.QSplitter(Qt.Orientation.Horizontal)
        self.top_split.setChildrenCollapsible(False)
        self.top_split.addWidget(self.q_ascan)
        self.top_split.addWidget(self.q_bscan)
        self.top_split.setSizes([480, 620])

        self.bot_split = W.QSplitter(Qt.Orientation.Horizontal)
        self.bot_split.setChildrenCollapsible(False)
        self.bot_split.addWidget(self.q_cscan)
        self.bot_split.addWidget(self.q_3d)
        self.bot_split.setSizes([500, 600])

        self.v_split = W.QSplitter(Qt.Orientation.Vertical)
        self.v_split.setChildrenCollapsible(False)
        self.v_split.addWidget(self.top_split)
        self.v_split.addWidget(self.bot_split)
        self.v_split.setSizes([410, 460])
        root.addWidget(self.v_split, 1)

    # --- Public API ---
    def toggle_maximize(self, quad_key: str) -> None:
        if quad_key not in self._quads:
            return
        if self._maximized_key == quad_key:
            self.restore_quad_layout()
            return

        if self._maximized_key is None:
            self._saved_v_sizes = self.v_split.sizes()
            self._saved_top_sizes = self.top_split.sizes()
            self._saved_bot_sizes = self.bot_split.sizes()

        self._maximized_key = quad_key
        for k, (frame, btn) in self._quads.items():
            is_target = k == quad_key
            frame.setVisible(is_target)
            btn.blockSignals(True)
            btn.setChecked(is_target)
            btn.setText("❐" if is_target else "⛶")
            btn.blockSignals(False)

        self.top_split.setVisible(quad_key in ("a", "b"))
        self.bot_split.setVisible(quad_key in ("c", "3d"))

    def restore_quad_layout(self) -> None:
        if self._maximized_key is None:
            return
        self._maximized_key = None
        self.top_split.setVisible(True)
        self.bot_split.setVisible(True)
        for frame, btn in self._quads.values():
            frame.setVisible(True)
            btn.blockSignals(True)
            btn.setChecked(False)
            btn.setText("⛶")
            btn.blockSignals(False)
        if self._saved_v_sizes:
            self.v_split.setSizes(self._saved_v_sizes)
        if self._saved_top_sizes:
            self.top_split.setSizes(self._saved_top_sizes)
        if self._saved_bot_sizes:
            self.bot_split.setSizes(self._saved_bot_sizes)

    def get_maximized_key(self) -> str | None:
        return self._maximized_key

    def set_flow_controls(self, method: str, motion_corr: str) -> None:
        self._syncing = True
        try:
            if method in ("pim", "dls_pim", "psm", "octa"):
                self.flow_method_combo.setCurrentText(method)
            if motion_corr in ("off", "common", "guard"):
                self.motion_corr_combo.setCurrentText(motion_corr)
        finally:
            self._syncing = False

    def set_phantom(self, phantom: Phantom3D) -> None:
        self._phantom = phantom
        if self._result is None:
            nz, ny, nx = phantom.shape
            self._iz = nz // 2
            self._iy = ny // 2
            self._ix = nx // 2
            self._render_all()

    def set_result(self, result: SimulationResult, phantom: Phantom3D | None = None) -> None:
        self._result = result
        if phantom is not None:
            self._phantom = phantom
        if self._is_3d_sim():
            n_b, n_z, n_x = result.complex_oct.shape
            self._iy = n_b // 2
            self._iz = n_z // 2
            self._ix = n_x // 2
        elif self._phantom is not None:
            nz, ny, nx = self._phantom.shape
            self._iy = ny // 2
            self._iz = nz // 2
            self._ix = nx // 2
        self.set_flow_controls(result.config.recon.flow_method, result.config.recon.motion_corr)
        self._render_all()

    def update_flow_volume(self, flow_vol: np.ndarray, flow_method: str) -> None:
        if self._result is None:
            return
        self._result.flow_volume = flow_vol
        self._result.flow_method = flow_method
        self._render_all()

    def cleanup(self) -> None:
        self.vol3d_widget.cleanup()

    # --- Helpers ---
    def _is_3d_sim(self) -> bool:
        """True when we have a true multi-B-scan simulated 3D OCT volume (N_y > 1)."""
        return self._result is not None and self._result.complex_oct.shape[0] > 1

    def _phantom_axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ph = self._phantom
        assert ph is not None
        nz, ny, nx = ph.shape
        dz, dy, dx = ph.voxel_size_um
        z = (np.arange(nz, dtype=np.float64) + 0.5) * dz
        y = ph.y_min_um + (np.arange(ny, dtype=np.float64) + 0.5) * dy
        x = ph.x_min_um + (np.arange(nx, dtype=np.float64) + 0.5) * dx
        return z, y, x

    def _active_3d_axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Axes governing the 3D/C-scan grid (full simulated OCT when N_y > 1, else 3D Phantom)."""
        if self._is_3d_sim():
            r = self._result
            assert r is not None
            return r.z_opl_um, r.y_um, r.x_um
        if self._phantom is not None:
            return self._phantom_axes()
        assert self._result is not None
        return self._result.z_opl_um, np.array([0.0]), self._result.x_um

    def _oct_indices_from_active(self) -> tuple[int, int, int]:
        """Map active (ix, iy, iz) onto simulated OCT array indices (ix_o, iy_o, iz_o)."""
        r = self._result
        assert r is not None
        if self._is_3d_sim():
            n_b, n_z, n_x = r.complex_oct.shape
            return (
                int(np.clip(self._ix, 0, n_x - 1)),
                int(np.clip(self._iy, 0, n_b - 1)),
                int(np.clip(self._iz, 0, n_z - 1)),
            )
        z_a, _, x_a = self._active_3d_axes()
        x_val = float(x_a[min(self._ix, len(x_a) - 1)])
        z_val = float(z_a[min(self._iz, len(z_a) - 1)])
        ix_o = int(np.argmin(np.abs(r.x_um - x_val)))
        iz_o = int(np.argmin(np.abs(r.z_opl_um - z_val)))
        return ix_o, 0, iz_o

    def _emit_flow_settings(self) -> None:
        if not self._syncing:
            self.flow_settings_changed.emit(
                self.flow_method_combo.currentText(),
                self.motion_corr_combo.currentText(),
            )

    def _on_global_signal(self, sig: str) -> None:
        if self._syncing or sig not in CANONICAL_SIGNALS:
            return
        self._syncing = True
        try:
            self.ascan_combo.setCurrentText(sig)
            self.bscan_combo.setCurrentText(sig)
            self.cscan_combo.setCurrentText(sig)
            self.vol3d_combo.setCurrentText(sig)
        finally:
            self._syncing = False
        self._render_all()

    def _on_view_signal(self, which: str, sig: str) -> None:
        if self._syncing:
            return
        if self.sync_check.isChecked() and sig in CANONICAL_SIGNALS:
            self._syncing = True
            try:
                self.global_signal.setCurrentText(sig)
                self.ascan_combo.setCurrentText(sig)
                self.bscan_combo.setCurrentText(sig)
                self.cscan_combo.setCurrentText(sig)
                self.vol3d_combo.setCurrentText(sig)
            finally:
                self._syncing = False
            self._render_all()
            return

        if which == "a":
            self._render_ascan()
        elif which == "b":
            self._render_bscan()
        elif which == "c":
            self._render_cscan()
        else:
            self._render_3d()

    def _on_vol3d_mode(self, idx: int) -> None:
        self.vol3d_widget.set_mode(idx)

    def _on_3d_slice_changed(self, ix: int, iy: int, iz: int) -> None:
        self._ix, self._iy, self._iz = ix, iy, iz
        self._update_coord_label()
        self._render_ascan()
        self._render_bscan()
        self._render_cscan()
        self._update_crosshairs()

    # --- Data Volume Helpers ---
    def _phantom_volume_zyx(self, signal_name: str) -> tuple[np.ndarray, np.ndarray, tuple[float, float], bool, str | object, bool]:
        """Return (vol_zyx, pg_lut, levels, signed, pv_cmap, is_labels) from the 3D phantom."""
        ph = self._phantom
        assert ph is not None
        if signal_name == "Doppler / Flow":
            vz = (ph.velocity_um_s[2] * 1e-3).astype(np.float32)
            vmax = max(float(np.max(np.abs(vz))), 0.25)
            return vz, diverging_doppler_lut(), (-vmax, vmax), True, DOPPLER_CMAP, False
        if signal_name == "Ground Truth":
            spd = (np.linalg.norm(ph.velocity_um_s, axis=0) * 1e-3).astype(np.float32)
            vmax = max(float(np.max(spd)), 0.25)
            return spd, hot_lut(), (0.0, vmax), False, "inferno", False
        if signal_name == "Phase (rad)":
            return ph.heterogeneity.astype(np.float32), diverging_doppler_lut(), (-2.5, 2.5), True, DOPPLER_CMAP, False
        return ph.labels.astype(np.float32), tissue_label_lut(), (0.0, 255.0), False, LABEL_CMAP, True

    def _sim_volume_zyx(self, signal_name: str) -> tuple[np.ndarray, np.ndarray, tuple[float, float], bool, str | object]:
        """Return (vol_zyx, pg_lut, levels, signed, pv_cmap) from simulated OCT result."""
        res = self._result
        assert res is not None
        if signal_name == "Intensity (dB)" or signal_name == "Structure + Flow Overlay":
            return res.structure_db.transpose(1, 0, 2), gray_lut(), (-55.0, 0.0), False, "gray"
        if signal_name == "SS Intensity (dB)" and res.ss_structure_db is not None:
            return res.ss_structure_db.transpose(1, 0, 2), gray_lut(), (-55.0, 0.0), False, "gray"
        if signal_name == "MS Intensity (dB)" and res.ms_structure_db is not None:
            return res.ms_structure_db.transpose(1, 0, 2), gray_lut(), (-120.0, -70.0), False, "gray"
        if signal_name == "Phase (rad)":
            return np.angle(res.complex_oct).astype(np.float32).transpose(1, 0, 2), diverging_doppler_lut(), (-np.pi, np.pi), True, DOPPLER_CMAP
        if signal_name == "Doppler / Flow":
            fv = (
                res.flow_volume.transpose(1, 0, 2)
                if res.flow_volume is not None
                else np.zeros_like(res.structure_db).transpose(1, 0, 2)
            )
            if res.flow_method == "octa":
                return fv, hot_lut(), (0.0, 1.0), False, "inferno"
            vmax = max(float(np.percentile(np.abs(fv), 99.5)) if fv.size else 1.0, 0.25)
            return fv, diverging_doppler_lut(), (-vmax, vmax), True, DOPPLER_CMAP
        if signal_name == "Ground Truth":
            gt = res.gt_expected_dphi_rad.transpose(1, 0, 2)
            vmax = max(float(np.max(np.abs(gt))), 0.25)
            return gt, diverging_doppler_lut(), (-vmax, vmax), True, DOPPLER_CMAP
        return res.structure_db.transpose(1, 0, 2), gray_lut(), (-55.0, 0.0), False, "gray"

    def _flow_vmax(self) -> float:
        res = self._result
        if res is None or res.flow_volume is None:
            return 1.0
        if res.flow_method == "octa":
            return 1.0
        return max(float(np.percentile(np.abs(res.flow_volume), 99.5)) if res.flow_volume.size else 1.0, 0.25)

    def _build_embedded_bscan(self, sig: str) -> EmbeddedBScan | None:
        """Build embedded simulated B-scan plane for 3D phantom display when N_y == 1."""
        res = self._result
        if res is None or self._is_3d_sim():
            return None
        y_pos = float(res.y_um[0]) if len(res.y_um) else 0.0
        xb = (float(res.x_um[0]), float(res.x_um[-1]))
        zb = (float(res.z_opl_um[0]), float(res.z_opl_um[-1]))
        if sig == "Structure + Flow Overlay" and res.flow_volume is not None:
            rgba = compose_structure_flow_rgba(
                res.structure_db[0],
                res.flow_volume[0],
                is_octa=(res.flow_method == "octa"),
                db_range=(-55.0, 0.0),
                flow_vmax=self._flow_vmax(),
            )
            return EmbeddedBScan(rgba, y_pos, xb, zb, (0.0, 255.0), "gray", is_rgba=True)

        vol, _, levels, _, pv_cmap = self._sim_volume_zyx(sig)
        return EmbeddedBScan(vol[:, 0, :], y_pos, xb, zb, levels, pv_cmap, is_rgba=False)

    # --- Rendering ---
    def _render_all(self) -> None:
        if self._result is None and self._phantom is None:
            return
        self._update_coord_label()
        self._render_ascan()
        self._render_bscan()
        self._render_cscan()
        self._render_3d()
        self._update_crosshairs()

    def _update_coord_label(self) -> None:
        if self._result is None and self._phantom is None:
            return
        z, y, x = self._active_3d_axes()
        ix = int(np.clip(self._ix, 0, len(x) - 1))
        iy = int(np.clip(self._iy, 0, len(y) - 1))
        iz = int(np.clip(self._iz, 0, len(z) - 1))
        self.coord_label.setText(f"x={x[ix]:.0f} µm  y={y[iy]:.0f} µm  z={z[iz]:.0f} µm")

    def _update_crosshairs(self) -> None:
        if self._result is None and self._phantom is None:
            return
        z_a, y_a, x_a = self._active_3d_axes()
        xv = float(x_a[int(np.clip(self._ix, 0, len(x_a) - 1))])
        yv = float(y_a[int(np.clip(self._iy, 0, len(y_a) - 1))])
        zv = float(z_a[int(np.clip(self._iz, 0, len(z_a) - 1))])

        if self.ascan_combo.currentText() != "Interferogram I(k)":
            self.ascan_zline.setVisible(True)
            self.ascan_zline.setPos(zv)
        else:
            self.ascan_zline.setVisible(False)

        if self.bscan_combo.currentText() != "Interferogram I(k, x)":
            self.bscan_vline.setVisible(True)
            self.bscan_hline.setVisible(True)
            self.bscan_vline.setPos(xv)
            self.bscan_hline.setPos(zv)
        else:
            self.bscan_vline.setVisible(False)
            self.bscan_hline.setVisible(False)

        self.cscan_vline.setPos(xv)
        # When N_y == 1 with simulated B-scan, highlight the B-scan's true Y position on the phantom C-scan
        if self._result is not None and not self._is_3d_sim() and len(self._result.y_um):
            self.cscan_hline.setPos(float(self._result.y_um[0]))
        else:
            self.cscan_hline.setPos(yv)

    def _render_ascan(self) -> None:
        if self._result is None and self._phantom is None:
            return
        sig = self.ascan_combo.currentText()
        if self._result is not None:
            ix_o, iy_o, iz_o = self._oct_indices_from_active()
            r = self._result
            if sig == "Interferogram I(k)":
                self.p_ascan.setLabel("bottom", "Wavenumber k", units="rad/µm")
                self.p_ascan.setLabel("left", "I(k)")
                self.ascan_curve.setData(r.k_rad_um, r.interferogram[iy_o, :, ix_o])
                self.ascan_overlay_curve.setVisible(False)
                self.ascan_zline.setVisible(False)
                return
            if sig == "Structure + Flow Overlay":
                self.p_ascan.setLabel("bottom", "Depth z", units="µm")
                self.p_ascan.setLabel("left", "Structure (dB) / Flow")
                self.ascan_curve.setData(r.z_opl_um, r.structure_db[iy_o, :, ix_o])
                if r.flow_volume is not None:
                    fv = r.flow_volume[iy_o, :, ix_o]
                    vmax = self._flow_vmax()
                    scaled = -55.0 + 55.0 * (np.clip(np.abs(fv) / vmax, 0.0, 1.0))
                    self.ascan_overlay_curve.setData(r.z_opl_um, scaled)
                    self.ascan_overlay_curve.setVisible(True)
                else:
                    self.ascan_overlay_curve.setVisible(False)
                self.ascan_zline.setVisible(True)
                self.ascan_zline.setPos(float(r.z_opl_um[iz_o]))
                return
            vol, _, _, _, _ = self._sim_volume_zyx(sig)
            self.p_ascan.setLabel("bottom", "Depth z", units="µm")
            self.p_ascan.setLabel("left", sig)
            self.ascan_curve.setData(r.z_opl_um, vol[:, iy_o, ix_o])
            self.ascan_overlay_curve.setVisible(False)
            self.ascan_zline.setVisible(True)
            self.ascan_zline.setPos(float(r.z_opl_um[iz_o]))
            return

        # Pre-simulation: show 3D phantom A-line
        vol, _, _, _, _, _ = self._phantom_volume_zyx(sig)
        z, y, x = self._phantom_axes()
        ix = int(np.clip(self._ix, 0, len(x) - 1))
        iy = int(np.clip(self._iy, 0, len(y) - 1))
        iz = int(np.clip(self._iz, 0, len(z) - 1))
        self.p_ascan.setLabel("bottom", "Depth z", units="µm")
        self.p_ascan.setLabel("left", sig)
        self.ascan_curve.setData(z, vol[:, iy, ix])
        self.ascan_overlay_curve.setVisible(False)
        self.ascan_zline.setVisible(True)
        self.ascan_zline.setPos(float(z[iz]))

    def _render_bscan(self) -> None:
        if self._result is None and self._phantom is None:
            return
        sig = self.bscan_combo.currentText()
        if sig == "Interferogram I(k, x)" and self._result is not None:
            _, iy_o, _ = self._oct_indices_from_active()
            ig = self._result.interferogram[iy_o]
            lo, hi = float(np.percentile(ig, 1.0)), float(np.percentile(ig, 99.0))
            if hi <= lo:
                hi = lo + 1.0
            self.p_bscan.setLabel("bottom", "A-line index")
            self.p_bscan.setLabel("left", "Spectral bin k")
            self.img_bscan.setLookupTable(gray_lut())
            self.img_bscan.setImage(ig, autoLevels=False, levels=(lo, hi))
            self.img_bscan.setRect(0.0, 0.0, ig.shape[1], ig.shape[0])
            self._update_crosshairs()
            return

        if sig == "Phantom Labels" or self._result is None:
            vol, lut, levels, _, _, _ = self._phantom_volume_zyx(sig)
            z, _, x = self._phantom_axes()
            iy_v = int(np.clip(self._iy, 0, vol.shape[1] - 1))
            self.img_bscan.setLookupTable(lut)
            self.img_bscan.setImage(vol[:, iy_v, :], autoLevels=False, levels=levels)
        elif sig == "Structure + Flow Overlay" and self._result.flow_volume is not None:
            _, iy_o, _ = self._oct_indices_from_active()
            z, x = self._result.z_opl_um, self._result.x_um
            rgba = compose_structure_flow_rgba(
                self._result.structure_db[iy_o],
                self._result.flow_volume[iy_o],
                is_octa=(self._result.flow_method == "octa"),
                db_range=(-55.0, 0.0),
                flow_vmax=self._flow_vmax(),
            )
            self.img_bscan.setLookupTable(None)
            self.img_bscan.setImage(rgba, autoLevels=False, levels=(0, 255))
        else:
            vol, lut, levels, _, _ = self._sim_volume_zyx(sig)
            _, iy_o, _ = self._oct_indices_from_active()
            z, x = self._result.z_opl_um, self._result.x_um
            self.img_bscan.setLookupTable(lut)
            self.img_bscan.setImage(vol[:, iy_o, :], autoLevels=False, levels=levels)

        self.p_bscan.setLabel("bottom", "x", units="µm")
        self.p_bscan.setLabel("left", "Depth z", units="µm")
        x0, x1 = float(x[0]), float(x[-1]) if len(x) > 1 else float(x[0]) + 10.0
        z0, z1 = float(z[0]), float(z[-1]) if len(z) > 1 else float(z[0]) + 10.0
        self.img_bscan.setRect(x0, z0, max(x1 - x0, 1.0), max(z1 - z0, 1.0))
        self._update_crosshairs()

    def _render_cscan(self) -> None:
        if self._result is None and self._phantom is None:
            return
        sig = self.cscan_combo.currentText()
        use_phantom = (sig == "Phantom Labels") or (not self._is_3d_sim() and self._phantom is not None)
        mode = self.cscan_mode.currentIndex()
        half = self.cscan_slab.value()

        def _project(vol: np.ndarray, iz: int, signed: bool) -> np.ndarray:
            iz = int(np.clip(iz, 0, vol.shape[0] - 1))
            if mode == 0:
                return vol[iz, :, :]
            z1 = max(0, iz - half)
            z2 = min(vol.shape[0], iz + half + 1)
            slab = vol[z1:z2, :, :]
            if mode == 1:
                if signed:
                    idx = np.argmax(np.abs(slab), axis=0)
                    return np.take_along_axis(slab, idx[None, :, :], axis=0)[0]
                return np.max(slab, axis=0)
            return np.mean(slab, axis=0)

        if use_phantom:
            vol, lut, levels, signed, _, _ = self._phantom_volume_zyx(sig)
            _, y, x = self._phantom_axes()
            iz_v = int(np.clip(self._iz, 0, vol.shape[0] - 1))
            enface = _project(vol, iz_v, signed)
            self.img_cscan.setLookupTable(lut)
            self.img_cscan.setImage(enface, autoLevels=False, levels=levels)
        elif sig == "Structure + Flow Overlay" and self._result is not None and self._result.flow_volume is not None:
            s_vol = self._result.structure_db.transpose(1, 0, 2)
            f_vol = self._result.flow_volume.transpose(1, 0, 2)
            y, x = self._result.y_um, self._result.x_um
            iz_v = int(np.clip(self._iz, 0, s_vol.shape[0] - 1))
            s_ef = _project(s_vol, iz_v, False)
            f_ef = _project(f_vol, iz_v, self._result.flow_method != "octa")
            rgba = compose_structure_flow_rgba(
                s_ef, f_ef, is_octa=(self._result.flow_method == "octa"), db_range=(-55.0, 0.0), flow_vmax=self._flow_vmax()
            )
            self.img_cscan.setLookupTable(None)
            self.img_cscan.setImage(rgba, autoLevels=False, levels=(0, 255))
        else:
            vol, lut, levels, signed, _ = self._sim_volume_zyx(sig)
            y, x = self._result.y_um, self._result.x_um  # type: ignore[union-attr]
            iz_v = int(np.clip(self._iz, 0, vol.shape[0] - 1))
            enface = _project(vol, iz_v, signed)
            self.img_cscan.setLookupTable(lut)
            self.img_cscan.setImage(enface, autoLevels=False, levels=levels)

        x0, x1 = float(x[0]), float(x[-1]) if len(x) > 1 else float(x[0]) + 10.0
        y0, y1 = float(y[0]), float(y[-1]) if len(y) > 1 else float(y[0]) + 10.0
        self.img_cscan.setRect(x0, y0, max(x1 - x0, 1.0), max(y1 - y0, 1.0))

    def _render_3d(self) -> None:
        if self._result is None and self._phantom is None:
            return
        sig = self.vol3d_combo.currentText()
        use_phantom = (sig == "Phantom 3D") or (not self._is_3d_sim() and self._phantom is not None)

        if use_phantom and self._phantom is not None:
            vol, _, levels, signed, pv_cmap, is_labels = self._phantom_volume_zyx(sig)
            z, y, x = self._phantom_axes()
            emb = self._build_embedded_bscan(sig) if (self._result is not None and not self._is_3d_sim()) else None
            self.vol3d_widget.set_volume(
                vol,
                x_axis=x,
                y_axis=y,
                z_axis=z,
                cmap=pv_cmap,
                signed=signed,
                levels=levels,
                is_labels=is_labels,
                embedded_bscan=emb,
                mode=self.vol3d_mode.currentIndex(),
                slice_idx=(self._ix, self._iy, self._iz),
            )
            return

        res = self._result
        assert res is not None
        if sig == "Structure + Flow Overlay" and res.flow_volume is not None:
            s_vol = res.structure_db.transpose(1, 0, 2)
            f_vol = res.flow_volume.transpose(1, 0, 2)
            is_octa = res.flow_method == "octa"
            vmax = self._flow_vmax()
            f_levels = (0.0, 1.0) if is_octa else (-vmax, vmax)
            self.vol3d_widget.set_volume(
                s_vol,
                x_axis=res.x_um,
                y_axis=res.y_um,
                z_axis=res.z_opl_um,
                cmap="gray",
                signed=False,
                levels=(-55.0, 0.0),
                flow_vol_zyx=f_vol,
                flow_levels=f_levels,
                is_octa=is_octa,
                mode=self.vol3d_mode.currentIndex(),
                slice_idx=(self._ix, self._iy, self._iz),
            )
        else:
            vol, _, levels, signed, pv_cmap = self._sim_volume_zyx(sig)
            self.vol3d_widget.set_volume(
                vol,
                x_axis=res.x_um,
                y_axis=res.y_um,
                z_axis=res.z_opl_um,
                cmap=pv_cmap,
                signed=signed,
                levels=levels,
                mode=self.vol3d_mode.currentIndex(),
                slice_idx=(self._ix, self._iy, self._iz),
            )

    # --- Mouse Click Handlers ---
    def _on_bscan_clicked(self, event) -> None:
        if self._result is None and self._phantom is None:
            return
        if self.bscan_combo.currentText() == "Interferogram I(k, x)":
            return
        pos = event.scenePos()
        vb = self.p_bscan.getViewBox()
        if not vb.sceneBoundingRect().contains(pos):
            return
        vb_pos = vb.mapSceneToView(pos)
        z, _, x = self._active_3d_axes()
        self._ix = int(np.argmin(np.abs(x - vb_pos.x())))
        self._iz = int(np.argmin(np.abs(z - vb_pos.y())))
        self._update_coord_label()
        self._render_ascan()
        self._render_cscan()
        self._update_crosshairs()
        self.vol3d_widget.set_slice_idx(self._ix, self._iy, self._iz)

    def _on_cscan_clicked(self, event) -> None:
        if self._result is None and self._phantom is None:
            return
        pos = event.scenePos()
        vb = self.p_cscan.getViewBox()
        if not vb.sceneBoundingRect().contains(pos):
            return
        vb_pos = vb.mapSceneToView(pos)
        _, y, x = self._active_3d_axes()
        self._ix = int(np.argmin(np.abs(x - vb_pos.x())))
        self._iy = int(np.argmin(np.abs(y - vb_pos.y())))
        self._update_coord_label()
        self._render_ascan()
        self._render_bscan()
        self._update_crosshairs()
        self.vol3d_widget.set_slice_idx(self._ix, self._iy, self._iz)
