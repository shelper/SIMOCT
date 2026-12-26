"""Simplified synchronized 2x2 Quad-View: A-Scan, B-Scan, C-Scan, and 3D Volume."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets as W
from PySide6.QtCore import Qt, Signal

from octsim.gui.volume3d import Volume3DWidget
from octsim.gui.widgets import diverging_doppler_lut, gray_lut, hot_lut, tissue_label_lut
from octsim.io.dataset import SimulationResult
from octsim.phantom.scene import Phantom3D

CANONICAL_SIGNALS = ["Intensity (dB)", "Phase (rad)", "Doppler / Flow", "Ground Truth"]
ASCAN_OPTIONS = ["Intensity (dB)", "Interferogram I(k)", "Phase (rad)", "Doppler / Flow", "Ground Truth"]
BSCAN_OPTIONS = [
    "Intensity (dB)", "Phase (rad)", "Doppler / Flow", "Ground Truth",
    "Interferogram I(k, x)", "SS Intensity (dB)", "MS Intensity (dB)", "Phantom Labels",
]
CSCAN_OPTIONS = ["Intensity (dB)", "Phase (rad)", "Doppler / Flow", "Ground Truth", "Phantom Labels"]
CSCAN_MODES = ["Depth Section (z)", "MIP (Slab)", "AIP (Slab)"]
VOL3D_OPTIONS = ["Intensity (dB)", "Phase (rad)", "Doppler / Flow", "Ground Truth", "Phantom 3D"]
VOL3D_MODES = ["3D MIP", "3D Alpha", "3D Ortho-Slices"]


def _quad_header(title: str, *widgets: W.QWidget) -> W.QWidget:
    bar = W.QWidget()
    bar.setStyleSheet("background:#1c2939; border-bottom:1px solid #2b3d54;")
    lay = W.QHBoxLayout(bar)
    lay.setContentsMargins(6, 3, 6, 3)
    lay.setSpacing(6)
    lbl = W.QLabel(f"<b>{title}</b>")
    lbl.setStyleSheet("color:#56d9c3; border:none;")
    lay.addWidget(lbl)
    lay.addStretch(1)
    for w in widgets:
        lay.addWidget(w)
    return bar


def _wrap_quad(header: W.QWidget, body: W.QWidget) -> W.QWidget:
    frame = W.QFrame()
    frame.setFrameShape(W.QFrame.Shape.StyledPanel)
    frame.setStyleSheet("QFrame { border:1px solid #2b3d54; background:#0e1723; }")
    lay = W.QVBoxLayout(frame)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    lay.addWidget(header)
    lay.addWidget(body, 1)
    return frame


class QuadViewWidget(W.QWidget):
    """Unified 2x2 quad-view with signal-type syncing and linked (x, y, z) crosshairs."""

    flow_settings_changed = Signal(str, str)  # (flow_method, motion_corr)

    def __init__(self, parent: W.QWidget | None = None) -> None:
        super().__init__(parent)
        self._phantom: Phantom3D | None = None
        self._result: SimulationResult | None = None
        self._syncing = False

        # Current crosshair indices inside active dataset (or phantom before sim)
        self._ix = 0
        self._iy = 0
        self._iz = 0

        root = W.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        # --- Top Global Sync Strip ---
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

        self.y_slider = W.QSlider(Qt.Orientation.Horizontal)
        self.y_slider.setFixedWidth(95)
        self.y_slider.valueChanged.connect(self._on_y_slider)

        self.z_slider = W.QSlider(Qt.Orientation.Horizontal)
        self.z_slider.setFixedWidth(95)
        self.z_slider.valueChanged.connect(self._on_z_slider)

        self.coord_label = W.QLabel("x=0 µm  y=0 µm  z=0 µm")
        self.coord_label.setStyleSheet("color:#9bd8ce; font-family:monospace;")

        sl.addWidget(self.sync_check)
        sl.addWidget(self.global_signal)
        sl.addSpacing(6)
        sl.addWidget(W.QLabel("Flow:"))
        sl.addWidget(self.flow_method_combo)
        sl.addWidget(W.QLabel("Motion:"))
        sl.addWidget(self.motion_corr_combo)
        sl.addSpacing(6)
        sl.addWidget(W.QLabel("Y:"))
        sl.addWidget(self.y_slider)
        sl.addWidget(W.QLabel("Z:"))
        sl.addWidget(self.z_slider)
        sl.addStretch(1)
        sl.addWidget(self.coord_label)
        root.addWidget(strip)

        # --- Quadrant 1: A-Scan (Top-Left) ---
        self.ascan_combo = W.QComboBox()
        self.ascan_combo.addItems(ASCAN_OPTIONS)
        self.ascan_combo.currentTextChanged.connect(lambda txt: self._on_view_signal("a", txt))
        self.p_ascan = pg.PlotWidget()
        self.p_ascan.setLabel("bottom", "Depth z", units="µm")
        self.p_ascan.showGrid(x=True, y=True, alpha=0.22)
        self.ascan_curve = self.p_ascan.plot(pen=pg.mkPen("#56d9c3", width=1.4))
        self.ascan_zline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#f5a65b", width=1.0, style=Qt.PenStyle.DashLine))
        self.p_ascan.addItem(self.ascan_zline)
        q_ascan = _wrap_quad(_quad_header("A-Scan", self.ascan_combo), self.p_ascan)

        # --- Quadrant 2: B-Scan X-Z (Top-Right) ---
        self.bscan_combo = W.QComboBox()
        self.bscan_combo.addItems(BSCAN_OPTIONS)
        self.bscan_combo.currentTextChanged.connect(lambda txt: self._on_view_signal("b", txt))
        self.p_bscan = pg.PlotWidget()
        self.p_bscan.setLabel("bottom", "x", units="µm")
        self.p_bscan.setLabel("left", "Depth z", units="µm")
        self.p_bscan.invertY(True)
        self.img_bscan = pg.ImageItem()
        self.p_bscan.addItem(self.img_bscan)
        self.bscan_vline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#56d9c3", width=1.0, style=Qt.PenStyle.DashLine))
        self.bscan_hline = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen("#f5a65b", width=1.0, style=Qt.PenStyle.DashLine))
        self.p_bscan.addItem(self.bscan_vline)
        self.p_bscan.addItem(self.bscan_hline)
        self.p_bscan.scene().sigMouseClicked.connect(self._on_bscan_clicked)
        q_bscan = _wrap_quad(_quad_header("B-Scan (X–Z)", self.bscan_combo), self.p_bscan)

        # --- Quadrant 3: C-Scan X-Y (Bottom-Left) ---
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
        self.cscan_vline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen("#56d9c3", width=1.0, style=Qt.PenStyle.DashLine))
        self.cscan_hline = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen("#56d9c3", width=1.0, style=Qt.PenStyle.DashLine))
        self.p_cscan.addItem(self.cscan_vline)
        self.p_cscan.addItem(self.cscan_hline)
        self.p_cscan.scene().sigMouseClicked.connect(self._on_cscan_clicked)
        q_cscan = _wrap_quad(
            _quad_header("C-Scan (X–Y)", self.cscan_combo, self.cscan_mode, self.cscan_slab),
            self.p_cscan,
        )

        # --- Quadrant 4: 3D View (Bottom-Right) ---
        self.vol3d_combo = W.QComboBox()
        self.vol3d_combo.addItems(VOL3D_OPTIONS)
        self.vol3d_combo.currentTextChanged.connect(lambda txt: self._on_view_signal("3d", txt))
        self.vol3d_mode = W.QComboBox()
        self.vol3d_mode.addItems(VOL3D_MODES)
        self.vol3d_mode.currentIndexChanged.connect(self._on_vol3d_mode)
        self.vol3d_reset = W.QPushButton("Reset")
        self.vol3d_reset.setFixedWidth(54)
        self.vol3d_widget = Volume3DWidget()
        self.vol3d_reset.clicked.connect(self.vol3d_widget.reset_camera)
        q_3d = _wrap_quad(
            _quad_header("3D View", self.vol3d_combo, self.vol3d_mode, self.vol3d_reset),
            self.vol3d_widget,
        )

        # --- 2x2 Resizable Splitters ---
        top_split = W.QSplitter(Qt.Orientation.Horizontal)
        top_split.setChildrenCollapsible(False)
        top_split.addWidget(q_ascan)
        top_split.addWidget(q_bscan)
        top_split.setSizes([500, 600])

        bot_split = W.QSplitter(Qt.Orientation.Horizontal)
        bot_split.setChildrenCollapsible(False)
        bot_split.addWidget(q_cscan)
        bot_split.addWidget(q_3d)
        bot_split.setSizes([550, 550])

        v_split = W.QSplitter(Qt.Orientation.Vertical)
        v_split.setChildrenCollapsible(False)
        v_split.addWidget(top_split)
        v_split.addWidget(bot_split)
        v_split.setSizes([450, 420])
        root.addWidget(v_split, 1)

    # --- Public API ---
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
            self._update_sliders(ny, nz)
            self._render_all()

    def set_result(self, result: SimulationResult, phantom: Phantom3D | None = None) -> None:
        self._result = result
        if phantom is not None:
            self._phantom = phantom
        n_b, n_z, n_x = result.complex_oct.shape
        self._iy = n_b // 2
        self._iz = n_z // 2
        self._ix = n_x // 2
        self.set_flow_controls(result.config.recon.flow_method, result.config.recon.motion_corr)
        self._update_sliders(n_b, n_z)
        self._render_all()

    def update_flow_volume(self, flow_vol: np.ndarray, flow_method: str) -> None:
        if self._result is None:
            return
        self._result.flow_volume = flow_vol
        self._result.flow_method = flow_method
        self._render_all()

    # --- Internal Sync & Sliders ---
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

    def _update_sliders(self, n_y: int, n_z: int) -> None:
        self.y_slider.blockSignals(True)
        self.z_slider.blockSignals(True)
        self.y_slider.setRange(0, max(0, n_y - 1))
        self.y_slider.setValue(min(self._iy, max(0, n_y - 1)))
        self.y_slider.setEnabled(n_y > 1)
        self.z_slider.setRange(0, max(0, n_z - 1))
        self.z_slider.setValue(min(self._iz, max(0, n_z - 1)))
        self.z_slider.blockSignals(False)
        self.y_slider.blockSignals(False)

    def _on_y_slider(self, val: int) -> None:
        self._iy = val
        self._update_coord_label()
        self._render_ascan()
        self._render_bscan()
        self._update_crosshairs()
        self.vol3d_widget.set_slice_idx(self._iz, self._iy, self._ix)

    def _on_z_slider(self, val: int) -> None:
        self._iz = val
        self._update_coord_label()
        self._render_cscan()
        self._update_crosshairs()
        self.vol3d_widget.set_slice_idx(self._iz, self._iy, self._ix)

    def _on_vol3d_mode(self, idx: int) -> None:
        self.vol3d_widget.set_slice_idx(self._iz, self._iy, self._ix)
        self.vol3d_widget.set_mode(idx)

    # --- Data Volume Helpers (returns (vol_y_z_x or vol_z_y_x, lut, levels, signed)) ---
    def _axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._result is not None:
            r = self._result
            y = r.y_um if len(r.y_um) else np.zeros(1)
            return r.z_opl_um, y, r.x_um
        ph = self._phantom
        assert ph is not None
        nz, ny, nx = ph.shape
        dz, dy, dx = ph.voxel_size_um
        z = (np.arange(nz) + 0.5) * dz
        y = ph.y_min_um + (np.arange(ny) + 0.5) * dy
        x = ph.x_min_um + (np.arange(nx) + 0.5) * dx
        return z, y, x

    def _signal_volume_zyx(self, signal_name: str) -> tuple[np.ndarray, np.ndarray, tuple[float, float], bool]:
        """Return 3D volume strictly in (Nz, Ny, Nx) order with (lut, levels, signed)."""
        res = self._result
        ph = self._phantom

        if signal_name in ("Phantom Labels", "Phantom 3D") or res is None:
            if ph is None:
                return np.zeros((4, 4, 4), dtype=np.float32), gray_lut(), (0.0, 1.0), False
            if signal_name == "Doppler / Flow":
                vz = ph.velocity_um_s[2] * 1e-3
                vmax = max(float(np.max(np.abs(vz))), 0.25)
                return vz.astype(np.float32), diverging_doppler_lut(), (-vmax, vmax), True
            if signal_name == "Ground Truth":
                spd = np.linalg.norm(ph.velocity_um_s, axis=0) * 1e-3
                vmax = max(float(np.max(spd)), 0.25)
                return spd.astype(np.float32), hot_lut(), (0.0, vmax), False
            if signal_name == "Phase (rad)":
                het = ph.heterogeneity
                return het.astype(np.float32), diverging_doppler_lut(), (-2.5, 2.5), True
            return ph.labels.astype(np.float32), tissue_label_lut(), (0.0, 255.0), False

        # Simulated data (stored as (N_b, N_z, N_x) -> transpose to (N_z, N_b, N_x))
        if signal_name == "Intensity (dB)":
            vol = res.structure_db.transpose(1, 0, 2)
            return vol, gray_lut(), (-55.0, 0.0), False
        if signal_name == "SS Intensity (dB)" and res.ss_structure_db is not None:
            return res.ss_structure_db.transpose(1, 0, 2), gray_lut(), (-55.0, 0.0), False
        if signal_name == "MS Intensity (dB)" and res.ms_structure_db is not None:
            return res.ms_structure_db.transpose(1, 0, 2), gray_lut(), (-120.0, -70.0), False
        if signal_name == "Phase (rad)":
            vol = np.angle(res.complex_oct).astype(np.float32).transpose(1, 0, 2)
            return vol, diverging_doppler_lut(), (-np.pi, np.pi), True
        if signal_name == "Doppler / Flow":
            if res.flow_volume is not None:
                fv = res.flow_volume.transpose(1, 0, 2)
            else:
                fv = np.zeros_like(res.structure_db).transpose(1, 0, 2)
            is_octa = res.flow_method == "octa"
            if is_octa:
                return fv, hot_lut(), (0.0, 1.0), False
            vmax = float(np.percentile(np.abs(fv), 99.5)) if fv.size else 1.0
            vmax = max(vmax, 0.25)
            return fv, diverging_doppler_lut(), (-vmax, vmax), True
        if signal_name == "Ground Truth":
            gt = res.gt_expected_dphi_rad.transpose(1, 0, 2)
            vmax = max(float(np.max(np.abs(gt))), 0.25)
            return gt, diverging_doppler_lut(), (-vmax, vmax), True

        # Fallback: Intensity
        return res.structure_db.transpose(1, 0, 2), gray_lut(), (-55.0, 0.0), False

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
        z, y, x = self._axes()
        ix = int(np.clip(self._ix, 0, len(x) - 1))
        iy = int(np.clip(self._iy, 0, len(y) - 1))
        iz = int(np.clip(self._iz, 0, len(z) - 1))
        self.coord_label.setText(f"x={x[ix]:.0f} µm  y={y[iy]:.0f} µm  z={z[iz]:.0f} µm")

    def _update_crosshairs(self) -> None:
        if self._result is None and self._phantom is None:
            return
        z, y, x = self._axes()
        ix = int(np.clip(self._ix, 0, len(x) - 1))
        iy = int(np.clip(self._iy, 0, len(y) - 1))
        iz = int(np.clip(self._iz, 0, len(z) - 1))
        xv, yv, zv = float(x[ix]), float(y[iy]), float(z[iz])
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
        self.cscan_hline.setPos(yv)

    def _render_ascan(self) -> None:
        if self._result is None and self._phantom is None:
            return
        sig = self.ascan_combo.currentText()
        z, y, x = self._axes()
        ix = int(np.clip(self._ix, 0, len(x) - 1))
        iy = int(np.clip(self._iy, 0, len(y) - 1))

        if sig == "Interferogram I(k)" and self._result is not None:
            self.p_ascan.setLabel("bottom", "Wavenumber k", units="rad/µm")
            self.p_ascan.setLabel("left", "I(k)")
            self.ascan_curve.setData(self._result.k_rad_um, self._result.interferogram[iy, :, ix])
            self.ascan_zline.setVisible(False)
            return

        vol, _, _, _ = self._signal_volume_zyx(sig)
        iy_v = int(np.clip(iy, 0, vol.shape[1] - 1))
        ix_v = int(np.clip(ix, 0, vol.shape[2] - 1))
        self.p_ascan.setLabel("bottom", "Depth z", units="µm")
        self.p_ascan.setLabel("left", sig)
        self.ascan_curve.setData(z, vol[:, iy_v, ix_v])
        self.ascan_zline.setVisible(True)
        self.ascan_zline.setPos(float(z[int(np.clip(self._iz, 0, len(z) - 1))]))

    def _render_bscan(self) -> None:
        if self._result is None and self._phantom is None:
            return
        sig = self.bscan_combo.currentText()
        if sig == "Interferogram I(k, x)" and self._result is not None:
            iy = int(np.clip(self._iy, 0, self._result.interferogram.shape[0] - 1))
            ig = self._result.interferogram[iy]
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

        vol, lut, levels, _ = self._signal_volume_zyx(sig)
        z, y, x = self._axes()
        if sig == "Phantom Labels" and self._phantom is not None:
            nz, ny, nx = self._phantom.shape
            dz, dy, dx = self._phantom.voxel_size_um
            z = (np.arange(nz) + 0.5) * dz
            x = self._phantom.x_min_um + (np.arange(nx) + 0.5) * dx
            iy_v = ny // 2 if self._result is not None else int(np.clip(self._iy, 0, ny - 1))
        else:
            iy_v = int(np.clip(self._iy, 0, vol.shape[1] - 1))

        self.p_bscan.setLabel("bottom", "x", units="µm")
        self.p_bscan.setLabel("left", "Depth z", units="µm")
        self.img_bscan.setLookupTable(lut)
        self.img_bscan.setImage(vol[:, iy_v, :], autoLevels=False, levels=levels)
        x0, x1 = float(x[0]), float(x[-1]) if len(x) > 1 else float(x[0]) + 10.0
        z0, z1 = float(z[0]), float(z[-1]) if len(z) > 1 else float(z[0]) + 10.0
        self.img_bscan.setRect(x0, z0, max(x1 - x0, 1.0), max(z1 - z0, 1.0))
        self._update_crosshairs()

    def _render_cscan(self) -> None:
        if self._result is None and self._phantom is None:
            return
        sig = self.cscan_combo.currentText()
        vol, lut, levels, signed = self._signal_volume_zyx(sig)
        z, y, x = self._axes()
        if sig == "Phantom Labels" and self._phantom is not None:
            nz, ny, nx = self._phantom.shape
            dy, dx = self._phantom.voxel_size_um[1], self._phantom.voxel_size_um[2]
            y = self._phantom.y_min_um + (np.arange(ny) + 0.5) * dy
            x = self._phantom.x_min_um + (np.arange(nx) + 0.5) * dx
            iz_v = int(np.clip(self._iz * nz / max(len(z), 1), 0, nz - 1))
        else:
            iz_v = int(np.clip(self._iz, 0, vol.shape[0] - 1))

        mode = self.cscan_mode.currentIndex()
        half = self.cscan_slab.value()
        z1 = max(0, iz_v - half)
        z2 = min(vol.shape[0], iz_v + half + 1)
        if mode == 0:
            enface = vol[iz_v, :, :]
        elif mode == 1:
            slab = vol[z1:z2, :, :]
            if signed:
                idx = np.argmax(np.abs(slab), axis=0)
                enface = np.take_along_axis(slab, idx[None, :, :], axis=0)[0]
            else:
                enface = np.max(slab, axis=0)
        else:
            enface = np.mean(vol[z1:z2, :, :], axis=0)

        self.img_cscan.setLookupTable(lut)
        self.img_cscan.setImage(enface, autoLevels=False, levels=levels)
        x0, x1 = float(x[0]), float(x[-1]) if len(x) > 1 else float(x[0]) + 10.0
        y0, y1 = float(y[0]), float(y[-1]) if len(y) > 1 else float(y[0]) + 10.0
        self.img_cscan.setRect(x0, y0, max(x1 - x0, 1.0), max(y1 - y0, 1.0))

    def _render_3d(self) -> None:
        if self._result is None and self._phantom is None:
            return
        sig = self.vol3d_combo.currentText()
        vol, lut, levels, signed = self._signal_volume_zyx(sig)
        # Downsample lightly along z/x if very large for silky-smooth mouse orbit
        sz = max(1, vol.shape[0] // 140)
        sx = max(1, vol.shape[2] // 180)
        v_disp = vol[::sz, :, ::sx]
        self.vol3d_widget.set_volume(
            v_disp,
            lut=lut,
            signed=signed,
            levels=levels,
            mode=self.vol3d_mode.currentIndex(),
            slice_idx=(self._iz // sz, self._iy, self._ix // sx),
        )

    # --- Mouse Click Handlers ---
    def _on_bscan_clicked(self, event) -> None:
        if self._result is None and self._phantom is None:
            return
        if self.bscan_combo.currentText() == "Interferogram I(k, x)":
            return
        pos = event.scenePos()
        if not self.p_bscan.sceneBoundingRect().contains(pos):
            return
        vb_pos = self.p_bscan.vb.mapSceneToView(pos)
        z, _, x = self._axes()
        self._ix = int(np.argmin(np.abs(x - vb_pos.x())))
        self._iz = int(np.argmin(np.abs(z - vb_pos.y())))
        self.z_slider.blockSignals(True)
        self.z_slider.setValue(self._iz)
        self.z_slider.blockSignals(False)
        self._update_coord_label()
        self._render_ascan()
        self._render_cscan()
        self._update_crosshairs()
        self.vol3d_widget.set_slice_idx(self._iz, self._iy, self._ix)

    def _on_cscan_clicked(self, event) -> None:
        if self._result is None and self._phantom is None:
            return
        pos = event.scenePos()
        if not self.p_cscan.sceneBoundingRect().contains(pos):
            return
        vb_pos = self.p_cscan.vb.mapSceneToView(pos)
        _, y, x = self._axes()
        self._ix = int(np.argmin(np.abs(x - vb_pos.x())))
        self._iy = int(np.argmin(np.abs(y - vb_pos.y())))
        self.y_slider.blockSignals(True)
        self.y_slider.setValue(self._iy)
        self.y_slider.blockSignals(False)
        self._update_coord_label()
        self._render_ascan()
        self._render_bscan()
        self._update_crosshairs()
        self.vol3d_widget.set_slice_idx(self._iz, self._iy, self._ix)
