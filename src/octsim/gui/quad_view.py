"""Synchronized maximizable 2x2 Quad-View: A-Scan, B-Scan, C-Scan, and PyVista 3D Volume."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets as W
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeySequence, QShortcut

from octsim.config.schema import SourceConfig
from octsim.gui.display_ranges import DisplayRanges
from octsim.gui.quad_state import (
    CSCAN_MODES,
    PHANTOM_SIGNAL_OPTIONS,
    QUAD_KEYS,
    SIM_SIGNAL_OPTIONS,
    axis_span,
    compute_coupled_ranges,
    compute_preview_interferogram,
    extract_phantom_volume,
    extract_sim_volume,
    project_cscan,
    roi_index_slice,
    sim_physical_z_um,
)
from octsim.gui.volume3d import (
    COLOR_A,
    COLOR_B,
    COLOR_C,
    PyVistaVolume3DWidget,
)
from octsim.gui.volume3d import (
    RENDER_MODES as VOL3D_MODES,
)
from octsim.gui.widgets import compose_structure_flow_rgba
from octsim.optics.spectrum import SpectrumGrid, build_spectrum_grid
from octsim.recon.provider import FlowReconstructionResult
from octsim.recon.psm_fallback import compute_psm_fallback

if TYPE_CHECKING:
    from octsim.phantom.scene import PhantomPreview
    from octsim.simulation import SimulationResult

__all__ = [
    "CSCAN_MODES",
    "PHANTOM_SIGNAL_OPTIONS",
    "QUAD_KEYS",
    "SIM_SIGNAL_OPTIONS",
    "QuadViewWidget",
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


def _make_roi_region(orientation: str, color_hex: str) -> pg.LinearRegionItem:
    c = QColor(color_hex)
    fill = QColor(c.red(), c.green(), c.blue(), 36)
    hover_fill = QColor(c.red(), c.green(), c.blue(), 58)
    item = pg.LinearRegionItem(
        orientation=orientation,
        brush=pg.mkBrush(fill),
        hoverBrush=pg.mkBrush(hover_fill),
        pen=pg.mkPen(color_hex, width=2.0),
        hoverPen=pg.mkPen(color_hex, width=3.0),
        swapMode="push",
    )
    item.setZValue(55)
    item.setVisible(False)
    return item


class QuadViewWidget(W.QWidget):
    """Unified 2x2 quad-view with dual phantom/simulation modes, coupled zoom, ROI, and offline PSM."""

    def __init__(self, parent: W.QWidget | None = None) -> None:
        super().__init__(parent)
        self._phantom: PhantomPreview | None = None
        self._result: SimulationResult | None = None
        self._source_cfg: SourceConfig = SourceConfig()
        self._preview_spec: SpectrumGrid | None = None
        self._view_mode: str = "phantom"  # "phantom" | "simulation"
        self._display_ranges = {}
        self._saved_signals: dict[str, dict[str, str]] = {
            "phantom": {k: PHANTOM_SIGNAL_OPTIONS[0] for k in QUAD_KEYS},
            "simulation": {k: SIM_SIGNAL_OPTIONS[0] for k in QUAD_KEYS},
        }
        self._last_signal_view = {"phantom": "a", "simulation": "a"}
        self._fallback_psm_cache: tuple[int, FlowReconstructionResult] | None = None

        self._syncing = False
        self._syncing_view_range = False
        self._rendering = False
        self._updating_lines = False
        self._updating_roi = False
        self._view_fitted = True

        # Coupled zoom tracking
        self._full_spans: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self._last_spans: tuple[float, float, float] = (1.0, 1.0, 1.0)

        # Shared physical bounds in µm. None means the full extent of either grid.
        self._roi_x: tuple[float, float] | None = None
        self._roi_y: tuple[float, float] | None = None
        self._roi_z: tuple[float, float] | None = None
        self._roi_repeat: tuple[float, float] | None = None
        self._vol3d_crop_origin: tuple[int, int, int] = (0, 0, 0)

        # Current crosshair indices inside active 3D coordinate system + synced physical µm location
        self._ix = 0
        self._iy = 0
        self._iz = 0
        self._cursor_xyz_um: tuple[float, float, float] | None = None
        self._ascan_has_overlay = False
        self._ascan_z_arr: np.ndarray | None = None
        self._ascan_sig_arr: np.ndarray | None = None
        self._ascan_k_arr: np.ndarray | None = None
        self._ascan_ig_arr: np.ndarray | None = None

        # Maximize/restore layout state
        self._maximized_key: str | None = None
        self._saved_v_sizes: list[int] | None = None
        self._saved_top_sizes: list[int] | None = None
        self._saved_bot_sizes: list[int] | None = None

        # Debounce timer for live 3D re-crop while dragging ROI bounds
        self._roi_3d_timer = QTimer(self)
        self._roi_3d_timer.setSingleShot(True)
        self._roi_3d_timer.setInterval(60)
        self._roi_3d_timer.timeout.connect(self._render_3d)

        root = W.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        root.addWidget(self._build_control_strip())
        hdr_a = self._build_ascan_quad()
        hdr_b = self._build_bscan_quad()
        hdr_c = self._build_cscan_quad()
        hdr_3d = self._build_vol3d_quad()

        self._combos: dict[str, W.QComboBox] = {
            "a": self.ascan_combo,
            "b": self.bscan_combo,
            "c": self.cscan_combo,
            "3d": self.vol3d_combo,
        }
        self._quads: dict[str, tuple[W.QFrame, W.QPushButton]] = {
            "a": (self.q_ascan, self._btn_max_a),
            "b": (self.q_bscan, self._btn_max_b),
            "c": (self.q_cscan, self._btn_max_c),
            "3d": (self.q_3d, self._btn_max_3d),
        }
        self._wire_maximize_controls(hdr_a, hdr_b, hdr_c, hdr_3d)
        root.addWidget(self._build_splitters(), 1)
        # Keep layout geometry stable without flashing empty axes and zero crosshairs.
        self._pending_plots = [self.p_ascan, self.p_bscan, self.p_cscan]
        for plot in self._pending_plots:
            policy = plot.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            plot.setSizePolicy(policy)
            plot.hide()

    # --- UI Construction ---
    def _build_control_strip(self) -> W.QWidget:
        strip = W.QWidget()
        strip.setObjectName("viewControls")
        strip.setStyleSheet(
            "QWidget#viewControls { background:#15202d; border:1px solid #2b3d54; border-radius:4px; }"
            "QPushButton, QPushButton:checked { background:#15202d; border:1px solid #374f67; "
            "border-radius:4px; padding:4px 10px; }"
            "QPushButton:hover { border-color:#7e95ad; }"
        )
        sl = W.QHBoxLayout(strip)
        sl.setContentsMargins(8, 4, 8, 4)
        sl.setSpacing(8)

        self.sync_check = W.QCheckBox("Sync Signal")
        self.sync_check.setChecked(True)
        self.sync_check.setToolTip("Keep all four views displaying the same signal type when changed")
        self.sync_check.toggled.connect(self._on_sync_toggled)

        self.fit_view_btn = W.QPushButton("Fit View")
        self.fit_view_btn.setToolTip("Scale A-Scan, B-Scan, C-Scan, and 3D views to fit their windows")
        self.fit_view_btn.clicked.connect(self.fit_all_views)

        self.roi_btn = W.QPushButton("Set ROI")
        self.roi_btn.setCheckable(True)
        self.roi_btn.setChecked(False)
        self.roi_btn.setToolTip("Toggle 3D ROI bounds: drag depth (Z) in A-Scan, X in B-Scan, and Y in C-Scan")
        self.roi_btn.toggled.connect(self._on_roi_mode_toggled)

        self.roi_confirm_btn = W.QPushButton("Confirm")
        self.roi_confirm_btn.setToolTip("Keep this crop on both tabs and hide the handles")
        self.roi_confirm_btn.clicked.connect(lambda: self.roi_btn.setChecked(False))
        self.roi_reset_btn = W.QPushButton("Reset")
        self.roi_reset_btn.setToolTip("Restore the full volume on both tabs")
        self.roi_reset_btn.clicked.connect(self.reset_roi)
        for button in (self.roi_confirm_btn, self.roi_reset_btn):
            button.setStyleSheet(
                "QPushButton { background:#223448; color:#cee0ee; padding:3px 8px; }"
                "QPushButton:hover { background:#2b435b; }"
            )
            button.hide()

        self.coord_label = W.QLabel("Preparing preview…")
        self.coord_label.setStyleSheet("color:#9bd8ce; font-family:monospace;")

        sl.addWidget(self.sync_check)
        sl.addWidget(self.fit_view_btn)
        self.ranges_btn = W.QPushButton("Display ranges…")
        self.ranges_btn.setToolTip("Set color limits for B-scan, C-scan and 3D signals")
        self.ranges_btn.clicked.connect(self._edit_ranges)
        sl.addWidget(self.ranges_btn)
        sl.addWidget(self.roi_btn)
        sl.addWidget(self.roi_confirm_btn)
        sl.addWidget(self.roi_reset_btn)
        sl.addStretch(1)
        sl.addWidget(self.coord_label)
        return strip

    def _build_ascan_quad(self) -> _QuadHeader:
        self.ascan_combo = W.QComboBox()
        self.ascan_combo.addItems(PHANTOM_SIGNAL_OPTIONS)
        self.ascan_combo.currentTextChanged.connect(lambda txt: self._on_view_signal("a", txt))

        self.ascan_sig_check = W.QCheckBox("Signal")
        self.ascan_sig_check.setChecked(True)
        self.ascan_sig_check.setStyleSheet(f"color:{COLOR_B}; font-weight:bold;")
        self.ascan_sig_check.setToolTip("Show/hide the depth A-line signal curve")
        self.ascan_sig_check.toggled.connect(self._on_ascan_visibility_changed)

        self.ascan_ig_check = W.QCheckBox("I(k)")
        self.ascan_ig_check.setChecked(True)
        self.ascan_ig_check.setStyleSheet("color:#ffcc4d; font-weight:bold;")
        self.ascan_ig_check.setToolTip("Show/hide the spectral interferogram I(k) overlay on right/top axes")
        self.ascan_ig_check.toggled.connect(self._on_ascan_visibility_changed)

        self.p_ascan = pg.PlotWidget()
        self.p_ascan.setLabel("bottom", "Depth z", units="µm")
        self.p_ascan.showGrid(x=True, y=True, alpha=0.22)
        self.ascan_curve = self.p_ascan.plot(pen=pg.mkPen(COLOR_B, width=1.6))
        self.ascan_overlay_curve = self.p_ascan.plot(pen=pg.mkPen(COLOR_A, width=1.3))
        self.ascan_overlay_curve.setVisible(False)
        self.ascan_zline = pg.InfiniteLine(
            angle=90,
            movable=True,
            pen=pg.mkPen(COLOR_C, width=2.0, style=Qt.PenStyle.DashLine),
            hoverPen=pg.mkPen(COLOR_C, width=3.2),
        )
        self.ascan_zline.setZValue(50)
        self.ascan_zline.sigDragged.connect(self._on_z_line_dragged)
        self.p_ascan.addItem(self.ascan_zline)
        self.ascan_hline = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=pg.mkPen(COLOR_B, width=1.8, style=Qt.PenStyle.DashLine),
            label="{value:.2f}",
            labelOpts={"position": 0.08, "color": COLOR_B, "fill": (14, 23, 35, 190)},
        )
        self.ascan_hline.setZValue(50)
        self.ascan_hline.setVisible(True)
        self.p_ascan.addItem(self.ascan_hline)
        self.ascan_sig_dot = pg.ScatterPlotItem(
            size=9, brush=pg.mkBrush(COLOR_B), pen=pg.mkPen("#0e1723", width=1.5)
        )
        self.ascan_sig_dot.setZValue(60)
        self.p_ascan.addItem(self.ascan_sig_dot)
        self.ascan_z_roi = _make_roi_region("vertical", COLOR_C)
        self.ascan_z_roi.sigRegionChanged.connect(lambda: self._on_roi_changed("z"))
        self.ascan_z_roi.sigRegionChangeFinished.connect(lambda: self._on_roi_finished("z"))
        self.p_ascan.addItem(self.ascan_z_roi)

        # Dual-axis overlay: spectral interferogram I(k) on right Y & top k axes
        pi_a = self.p_ascan.getPlotItem()
        self.ascan_ig_vb = pg.ViewBox()
        self.ascan_ig_vb.setZValue(-10)
        self.ascan_ig_vb.setMouseEnabled(x=False, y=False)
        pi_a.scene().addItem(self.ascan_ig_vb)
        ax_r = pi_a.getAxis("right")
        ax_t = pi_a.getAxis("top")
        pi_a.getAxis("left").setWidth(56)
        ax_r.setWidth(56)
        ax_r.linkToView(self.ascan_ig_vb)
        ax_t.linkToView(self.ascan_ig_vb)
        for ax in (ax_r, ax_t):
            ax.setPen("#ffcc4d")
            ax.setTextPen("#ffcc4d")
        pi_a.setLabel("right", "Interferogram I(k)", color="#ffcc4d")
        pi_a.setLabel("top", "Wavenumber k", units="rad/µm", color="#ffcc4d")
        pi_a.showAxis("right", show=True)
        pi_a.showAxis("top", show=True)
        self.ascan_ig_curve = pg.PlotCurveItem(pen=pg.mkPen(QColor(255, 204, 77, 225), width=1.4))
        self.ascan_ig_curve.setVisible(True)
        self.ascan_ig_vb.addItem(self.ascan_ig_curve)
        self.ascan_ig_hline = pg.InfiniteLine(
            angle=0,
            movable=False,
            pen=pg.mkPen("#ffcc4d", width=1.8, style=Qt.PenStyle.DashLine),
            label="{value:.4g}",
            labelOpts={"position": 0.92, "color": "#ffcc4d", "fill": (14, 23, 35, 190)},
        )
        self.ascan_ig_hline.setZValue(50)
        self.ascan_ig_vb.addItem(self.ascan_ig_hline)
        self.ascan_ig_dot = pg.ScatterPlotItem(
            size=9, brush=pg.mkBrush("#ffcc4d"), pen=pg.mkPen("#0e1723", width=1.5)
        )
        self.ascan_ig_dot.setZValue(60)
        self.ascan_ig_vb.addItem(self.ascan_ig_dot)

        self.p_ascan.getViewBox().sigResized.connect(self._sync_ascan_ig_vb)
        self.p_ascan.getViewBox().sigXRangeChanged.connect(lambda *_: self._on_ascan_xrange_changed())
        self.p_ascan.scene().sigMouseClicked.connect(self._on_ascan_clicked)
        self.p_ascan.setToolTip(
            "Depth A-line (left/bottom) and interferogram I(k) (right/top); click or drag line to select depth (z)"
        )
        self._btn_max_a = _make_max_button()
        hdr_a = _QuadHeader("A-Scan", self._btn_max_a, self.ascan_combo, self.ascan_sig_check, self.ascan_ig_check)
        self.q_ascan = _wrap_quad(hdr_a, self.p_ascan)
        return hdr_a

    def _build_bscan_quad(self) -> _QuadHeader:
        self.bscan_combo = W.QComboBox()
        self.bscan_combo.addItems(PHANTOM_SIGNAL_OPTIONS)
        self.bscan_combo.currentTextChanged.connect(lambda txt: self._on_view_signal("b", txt))
        self.p_bscan = pg.PlotWidget()
        self.p_bscan.setLabel("bottom", "x", units="µm")
        self.p_bscan.setLabel("left", "Depth z", units="µm")
        self.p_bscan.invertY(True)
        self.img_bscan = pg.ImageItem()
        self.p_bscan.addItem(self.img_bscan)
        self.bscan_vline = pg.InfiniteLine(
            angle=90,
            movable=True,
            pen=pg.mkPen(COLOR_A, width=2.2, style=Qt.PenStyle.DashLine),
            hoverPen=pg.mkPen(COLOR_A, width=3.2),
        )
        self.bscan_hline = pg.InfiniteLine(
            angle=0,
            movable=True,
            pen=pg.mkPen(COLOR_C, width=2.2, style=Qt.PenStyle.DashLine),
            hoverPen=pg.mkPen(COLOR_C, width=3.2),
        )
        self.bscan_vline.setZValue(50)
        self.bscan_hline.setZValue(50)
        self.bscan_vline.sigDragged.connect(self._on_x_line_dragged)
        self.bscan_hline.sigDragged.connect(self._on_z_line_dragged)
        self.p_bscan.addItem(self.bscan_vline)
        self.p_bscan.addItem(self.bscan_hline)
        self.bscan_x_roi = _make_roi_region("vertical", COLOR_A)
        self.bscan_x_roi.sigRegionChanged.connect(lambda: self._on_roi_changed("x"))
        self.bscan_x_roi.sigRegionChangeFinished.connect(lambda: self._on_roi_finished("x"))
        self.p_bscan.addItem(self.bscan_x_roi)
        self.p_bscan.getViewBox().sigRangeChanged.connect(lambda *_: self._on_view_range_changed("b"))
        self.p_bscan.scene().sigMouseClicked.connect(self._on_bscan_clicked)
        self.p_bscan.setToolTip("Click or drag lines to select A-line (x) and depth (z)")
        self._btn_max_b = _make_max_button()
        hdr_b = _QuadHeader("B-Scan (X–Z)", self._btn_max_b, self.bscan_combo)
        self.q_bscan = _wrap_quad(hdr_b, self.p_bscan)
        return hdr_b

    def _build_cscan_quad(self) -> _QuadHeader:
        self.cscan_combo = W.QComboBox()
        self.cscan_combo.addItems(PHANTOM_SIGNAL_OPTIONS)
        self.cscan_combo.currentTextChanged.connect(lambda txt: self._on_view_signal("c", txt))
        self.cscan_mode = W.QComboBox()
        self.cscan_mode.addItems(CSCAN_MODES)
        self.cscan_mode.currentIndexChanged.connect(self._render_cscan)
        self.p_cscan = pg.PlotWidget()
        self.p_cscan.setLabel("bottom", "x", units="µm")
        self.p_cscan.setLabel("left", "y", units="µm")
        self.img_cscan = pg.ImageItem()
        self.p_cscan.addItem(self.img_cscan)
        self.cscan_vline = pg.InfiniteLine(
            angle=90,
            movable=True,
            pen=pg.mkPen(COLOR_A, width=2.2, style=Qt.PenStyle.DashLine),
            hoverPen=pg.mkPen(COLOR_A, width=3.2),
        )
        self.cscan_hline = pg.InfiniteLine(
            angle=0,
            movable=True,
            pen=pg.mkPen(COLOR_B, width=2.4, style=Qt.PenStyle.DashLine),
            hoverPen=pg.mkPen(COLOR_B, width=3.4),
        )
        self.cscan_vline.setZValue(50)
        self.cscan_hline.setZValue(50)
        self.cscan_vline.sigDragged.connect(self._on_x_line_dragged)
        self.cscan_hline.sigDragged.connect(self._on_y_line_dragged)
        self.p_cscan.addItem(self.cscan_vline)
        self.p_cscan.addItem(self.cscan_hline)
        self.cscan_y_roi = _make_roi_region("horizontal", COLOR_B)
        self.cscan_y_roi.sigRegionChanged.connect(lambda: self._on_roi_changed("y"))
        self.cscan_y_roi.sigRegionChangeFinished.connect(lambda: self._on_roi_finished("y"))
        self.p_cscan.addItem(self.cscan_y_roi)
        self.p_cscan.getViewBox().sigRangeChanged.connect(lambda *_: self._on_view_range_changed("c"))
        self.p_cscan.scene().sigMouseClicked.connect(self._on_cscan_clicked)
        self.p_cscan.setToolTip("Click or drag lines to select B-scan cross-section (y) and A-line (x)")
        self._btn_max_c = _make_max_button()
        hdr_c = _QuadHeader("C-Scan (X–Y)", self._btn_max_c, self.cscan_combo, self.cscan_mode)
        self.q_cscan = _wrap_quad(hdr_c, self.p_cscan)
        return hdr_c

    def _build_vol3d_quad(self) -> _QuadHeader:
        self.vol3d_combo = W.QComboBox()
        self.vol3d_combo.addItems(PHANTOM_SIGNAL_OPTIONS)
        self.vol3d_combo.currentTextChanged.connect(lambda txt: self._on_view_signal("3d", txt))
        self.vol3d_mode = W.QComboBox()
        self.vol3d_mode.addItems(VOL3D_MODES)
        self.vol3d_mode.currentIndexChanged.connect(self._on_vol3d_mode)
        self.vol3d_widget = PyVistaVolume3DWidget()
        self._btn_max_3d = _make_max_button()
        hdr_3d = _QuadHeader("3D View (PyVista)", self._btn_max_3d, self.vol3d_combo, self.vol3d_mode)
        self.q_3d = _wrap_quad(hdr_3d, self.vol3d_widget)
        return hdr_3d

    def _wire_maximize_controls(
        self, hdr_a: _QuadHeader, hdr_b: _QuadHeader, hdr_c: _QuadHeader, hdr_3d: _QuadHeader
    ) -> None:
        for key, hdr, btn in (
            ("a", hdr_a, self._btn_max_a),
            ("b", hdr_b, self._btn_max_b),
            ("c", hdr_c, self._btn_max_c),
            ("3d", hdr_3d, self._btn_max_3d),
        ):
            btn.clicked.connect(lambda _=False, k=key: self.toggle_maximize(k))
            hdr.double_clicked.connect(lambda k=key: self.toggle_maximize(k))
        self._esc_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._esc_shortcut.activated.connect(self.restore_quad_layout)

    def _build_splitters(self) -> W.QSplitter:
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
        return self.v_split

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
        QTimer.singleShot(0, self._sync_ascan_ig_vb)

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
        QTimer.singleShot(0, self._sync_ascan_ig_vb)

    def get_maximized_key(self) -> str | None:
        return self._maximized_key

    def set_view_mode(self, mode: str) -> None:
        if mode not in ("phantom", "simulation"):
            raise ValueError(f"Unknown view mode: {mode}")
        if mode == self._view_mode:
            return
        if (self._view_mode == "phantom" and self._phantom is not None) or self._active_is_sim():
            self._record_cursor_xyz()
        for k, cb in self._combos.items():
            self._saved_signals[self._view_mode][k] = cb.currentText()

        self._view_mode = mode
        options = PHANTOM_SIGNAL_OPTIONS if mode == "phantom" else SIM_SIGNAL_OPTIONS
        saved = self._saved_signals[mode]
        self._syncing = True
        try:
            for k, cb in self._combos.items():
                cb.blockSignals(True)
                cb.clear()
                cb.addItems(options)
                target = saved.get(k, options[0])
                cb.setCurrentText(target if target in options else options[0])
                cb.blockSignals(False)
        finally:
            self._syncing = False

        self._refresh_active_view()

    def _refresh_active_view(self) -> None:
        """Rebind shared controls to this grid without resetting the user's view."""
        self._roi_3d_timer.stop()
        if not self._has_active_data():
            return
        self._apply_cursor_xyz()
        self._sync_roi_widgets()
        self._render_all(fit_ascan_y=True)
        if self._view_fitted:
            self._fit_scan_ranges()

    def get_view_mode(self) -> str:
        return self._view_mode

    def clear_result(self, *, reset_cursor: bool = False) -> None:
        self._result = None
        self._fallback_psm_cache = None
        if reset_cursor:
            self._cursor_xyz_um = None
            self._clear_roi()
            self._view_fitted = True
            self.vol3d_widget.fit_view()

    def set_phantom(
        self,
        phantom: PhantomPreview,
        source_cfg: SourceConfig | None = None,
        *,
        clear_result: bool = False,
    ) -> None:
        if clear_result:
            self.clear_result(reset_cursor=True)
        if source_cfg is not None:
            self._source_cfg = source_cfg
            self._preview_spec = None
        self._phantom = phantom
        if self._view_mode == "phantom":
            self._refresh_active_view()

    def set_result(self, result: SimulationResult, phantom: PhantomPreview | None = None) -> None:
        if result is not self._result:
            self._fallback_psm_cache = None
        self._result = result
        if phantom is not None:
            self._phantom = phantom
        if self._active_is_sim() or phantom is not None:
            self._refresh_active_view()

    def update_flow_result(self, flow_res: FlowReconstructionResult | None) -> None:
        if self._result is None:
            return
        if flow_res is None:
            self._result.flow_config = None
            self._result.flow_volume = None
            self._result.flow_method = ""
            self._result.flow_unit = ""
            self._result.flow_vmin = None
            self._result.flow_vmax = None
            self._result.flow_provider = ""
            self._fallback_psm_cache = None
        else:
            self._result.flow_config = flow_res.config
            self._result.flow_volume = flow_res.values
            self._result.flow_method = flow_res.algorithm
            self._result.flow_signed = flow_res.signed
            self._result.flow_unit = flow_res.unit
            self._result.flow_vmin = flow_res.suggested_vmin
            self._result.flow_vmax = flow_res.suggested_vmax
            self._result.flow_provider = flow_res.provider_id
        if self._active_is_sim():
            self._render_all(fit_ascan_y=True)

    def fit_all_views(self) -> None:
        self._view_fitted = True
        self.vol3d_widget.fit_view()
        if not self._has_active_data():
            return
        self._fit_scan_ranges()

    def _fit_scan_ranges(self) -> None:
        if self._active_is_sim():
            r = self._result
            assert r is not None
            bx0, bx1 = axis_span(r.x_um)
            bz0, bz1 = axis_span(self._sim_z_axis(r))
            cx0, cx1 = bx0, bx1
            if r.complex_oct.shape[0] <= 1 and self._phantom is not None:
                cy0, cy1 = axis_span(self._phantom_axes()[1])
            else:
                cy0, cy1 = self._sim_y_extent(r)
        else:
            if self._phantom is None:
                return
            z_ph, y_ph, x_ph = self._phantom_axes()
            bx0, bx1 = axis_span(x_ph)
            bz0, bz1 = axis_span(z_ph)
            cx0, cx1 = bx0, bx1
            cy0, cy1 = axis_span(y_ph)

        prev = self._syncing_view_range
        self._syncing_view_range = True
        try:
            self.p_bscan.getViewBox().setRange(xRange=(bx0, bx1), yRange=(bz0, bz1), padding=0.02)
            self.p_cscan.getViewBox().setRange(xRange=(cx0, cx1), yRange=(cy0, cy1), padding=0.02)
            self.p_ascan.getViewBox().setXRange(bz0, bz1, padding=0.02)
            if self.ascan_sig_check.isChecked():
                self._fit_ascan_sig_y()
            if self.ascan_ig_check.isChecked():
                self._fit_ig_vb_from_data()

            b_rng = self.p_bscan.getViewBox().viewRange()
            c_rng = self.p_cscan.getViewBox().viewRange()
            spans = (
                max(b_rng[0][1] - b_rng[0][0], 1e-6),
                max(c_rng[1][1] - c_rng[1][0], 1e-6),
                max(b_rng[1][1] - b_rng[1][0], 1e-6),
            )
            self._full_spans = spans
            self._last_spans = spans
        finally:
            self._syncing_view_range = prev

        self._update_ascan_markers()

    def _clear_roi(self) -> None:
        self._roi_3d_timer.stop()
        self._roi_x = self._roi_y = self._roi_z = self._roi_repeat = None
        self.roi_btn.setChecked(False)

    def reset_roi(self) -> None:
        self._clear_roi()
        self._sync_roi_widgets()
        self._render_cscan()
        self._render_3d()

    def cleanup(self) -> None:
        self._roi_3d_timer.stop()
        self.vol3d_widget.cleanup()

    # --- State & Coordinate Helpers ---
    def _has_active_data(self) -> bool:
        if self._view_mode == "simulation":
            return self._result is not None
        return self._result is not None or self._phantom is not None

    def _active_is_sim(self) -> bool:
        return self._view_mode == "simulation" and self._result is not None

    def _is_3d_sim(self) -> bool:
        return self._active_is_sim() and self._result is not None and self._result.complex_oct.shape[0] > 1

    def _bscan_has_multi_y(self) -> bool:
        return (not self._active_is_sim()) or self._is_3d_sim()

    def _phantom_axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ph = self._phantom
        assert ph is not None
        nz, ny, nx = ph.shape
        dz, dy, dx = ph.voxel_size_um
        z = ph.z_origin_um + (np.arange(nz, dtype=np.float64) + 0.5) * dz
        y = ph.y_min_um + (np.arange(ny, dtype=np.float64) + 0.5) * dy
        x = ph.x_min_um + (np.arange(nx, dtype=np.float64) + 0.5) * dx
        return z, y, x

    def _sim_z_axis(self, result: SimulationResult | None = None) -> np.ndarray:
        r = self._result if result is None else result
        assert r is not None
        return sim_physical_z_um(r, self._phantom)

    def _active_3d_axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._active_is_sim():
            r = self._result
            assert r is not None
            y_ax = (
                r.y_um
                if (len(r.y_um) <= 1 or float(np.ptp(r.y_um)) > 1e-6)
                else np.arange(len(r.y_um), dtype=np.float64)
            )
            return self._sim_z_axis(r), y_ax, r.x_um
        if self._phantom is not None:
            return self._phantom_axes()
        assert self._result is not None
        return self._sim_z_axis(self._result), np.array([0.0]), self._result.x_um

    def _sim_y_extent(self, r: SimulationResult) -> tuple[float, float]:
        _, y_ax, _ = self._active_3d_axes()
        if len(y_ax) <= 1:
            y0 = float(y_ax[0]) if len(y_ax) else 0.0
            hy = max(float(r.config.optics.beam_waist_um), 10.0)
            return (y0 - hy, y0 + hy)
        return axis_span(y_ax)

    def _record_cursor_xyz(self) -> None:
        if not self._has_active_data():
            return
        z, y, x = self._active_3d_axes()
        ix = int(np.clip(self._ix, 0, len(x) - 1))
        iy = int(np.clip(self._iy, 0, len(y) - 1))
        iz = int(np.clip(self._iz, 0, len(z) - 1))
        x_val, z_val = float(x[ix]), float(z[iz])
        if (not self._bscan_has_multi_y()) and self._cursor_xyz_um is not None:
            y_val = float(self._cursor_xyz_um[1])
        else:
            y_val = float(y[iy])
        self._cursor_xyz_um = (x_val, y_val, z_val)

    def _apply_cursor_xyz(self) -> None:
        if not self._has_active_data():
            return
        z, y, x = self._active_3d_axes()
        if self._cursor_xyz_um is None:
            self._ix, self._iy, self._iz = len(x) // 2, len(y) // 2, len(z) // 2
            self._record_cursor_xyz()
            return
        cx, cy, cz = self._cursor_xyz_um
        self._ix = int(np.argmin(np.abs(x - cx)))
        self._iy = int(np.argmin(np.abs(y - cy))) if self._bscan_has_multi_y() else 0
        self._iz = int(np.argmin(np.abs(z - cz)))

    def _oct_indices_from_active(self) -> tuple[int, int, int]:
        r = self._result
        assert r is not None
        n_b, n_z, n_x = r.complex_oct.shape
        return (
            int(np.clip(self._ix, 0, n_x - 1)),
            int(np.clip(self._iy, 0, n_b - 1)),
            int(np.clip(self._iz, 0, n_z - 1)),
        )

    def _effective_flow(self) -> tuple[np.ndarray, bool, float | None, float | None]:
        """Return server flow volume when available, else lazy cached offline Kasai PSM fallback."""
        res = self._result
        assert res is not None
        if res.flow_volume is not None:
            # Expand repeats only for display alongside the raw B-scan stack.
            fv = res.flow_volume
            if len(fv) != len(res.complex_oct):
                fv = np.repeat(fv, len(res.complex_oct) // len(fv), axis=0)
            if res.flow_method in {"state", "gate", "head"}:
                fv = np.repeat(fv[:, :, ::8], 8, axis=2)[:, :, :fv.shape[2]]
            return fv, res.flow_signed, res.flow_vmin, res.flow_vmax
        rid = id(res)
        if self._fallback_psm_cache is None or self._fallback_psm_cache[0] != rid:
            self._fallback_psm_cache = (rid, compute_psm_fallback(res.complex_oct))
        fres = self._fallback_psm_cache[1]
        return fres.values, fres.signed, fres.suggested_vmin, fres.suggested_vmax

    def _flow_vmax(self) -> float:
        if self._result is None:
            return 1.0
        fv, signed, vmin, vmax = self._effective_flow()
        if vmax is not None and vmax > 1e-6:
            return float(max(abs(vmax), abs(vmin or 0.0)))
        if not np.isfinite(fv).any():
            return 1.0
        if not signed:
            return max(float(np.nanpercentile(fv, 99.5)) if fv.size else 1.0, 0.1)
        return max(float(np.nanpercentile(np.abs(fv), 99.5)) if fv.size else 1.0, 0.25)

    def _fit_ascan_sig_y(self) -> None:
        if self._ascan_sig_arr is None or not np.isfinite(self._ascan_sig_arr).any():
            return
        y_lo = float(np.nanmin(self._ascan_sig_arr))
        y_hi = float(np.nanmax(self._ascan_sig_arr))
        if y_hi <= y_lo:
            y_lo -= 0.5
            y_hi += 0.5
        self.p_ascan.getViewBox().setYRange(y_lo, y_hi, padding=0.06)

    def _fit_ig_vb_from_data(self) -> None:
        if self._ascan_k_arr is None or self._ascan_ig_arr is None or len(self._ascan_k_arr) == 0:
            return
        k0, k1 = axis_span(self._ascan_k_arr)
        y0 = float(np.nanmin(self._ascan_ig_arr))
        y1 = float(np.nanmax(self._ascan_ig_arr))
        if y1 <= y0:
            y0 -= 0.5
            y1 += 0.5
        self.ascan_ig_vb.disableAutoRange()
        self.ascan_ig_vb.setRange(xRange=(k0, k1), yRange=(y0, y1), padding=0.02)

    # --- ROI Handlers ---
    def _uses_repeat_axis(self) -> bool:
        # BM frames at a single position have indices, not physical Y coordinates.
        r = self._result
        return self._active_is_sim() and r is not None and len(r.y_um) > 1 and np.ptp(r.y_um) <= 1e-6

    def _sync_roi_widgets(self) -> None:
        if not self._has_active_data():
            return
        z, y, x = self._active_3d_axes()
        if len(y) == 1 and self._phantom is not None:
            y = self._phantom_axes()[1]
        y_roi = self._roi_repeat if self._uses_repeat_axis() else self._roi_y
        self._updating_roi = True
        try:
            for region, axis, selection in (
                (self.bscan_x_roi, x, self._roi_x),
                (self.cscan_y_roi, y, y_roi),
                (self.ascan_z_roi, z, self._roi_z),
            ):
                # Only clip the displayed handles. The other tab may cover a wider range.
                bounds = axis_span(axis)
                region.setBounds(bounds)
                region.setRegion(bounds if selection is None else np.clip(selection, *bounds))
        finally:
            self._updating_roi = False

    def _on_roi_mode_toggled(self, checked: bool) -> None:
        self.ascan_z_roi.setVisible(checked)
        self.bscan_x_roi.setVisible(checked)
        self.cscan_y_roi.setVisible(checked)
        self.roi_confirm_btn.setVisible(checked)
        self.roi_reset_btn.setVisible(checked)
        if checked:
            self._sync_roi_widgets()
        elif self._roi_3d_timer.isActive():
            self._roi_3d_timer.stop()
            self._render_3d()

    def _on_roi_changed(self, axis_key: str) -> None:
        if self._updating_roi or not self._has_active_data():
            return
        region = {"x": self.bscan_x_roi, "y": self.cscan_y_roi, "z": self.ascan_z_roi}[axis_key]
        lo, hi = sorted(region.getRegion())
        selection = None if (lo, hi) == tuple(region.lines[0].bounds()) else (float(lo), float(hi))
        if axis_key == "x":
            self._roi_x = selection
        elif axis_key == "y" and self._uses_repeat_axis():
            self._roi_repeat = selection
        elif axis_key == "y":
            self._roi_y = selection
        else:
            self._roi_z = selection
            self._render_cscan()
        self._roi_3d_timer.start()

    def _on_roi_finished(self, axis_key: str) -> None:
        if self._updating_roi or not self._has_active_data():
            return
        self._roi_3d_timer.stop()
        if axis_key == "z":
            self._render_cscan()
        self._render_3d()

    # --- Signal & Control Slots ---
    def _on_sync_toggled(self, checked: bool) -> None:
        if checked:
            # Each tab has its own signal vocabulary but follows the same sync switch.
            for mode, signals in self._saved_signals.items():
                chosen = signals[self._last_signal_view[mode]]
                self._saved_signals[mode] = dict.fromkeys(QUAD_KEYS, chosen)
            key = self._last_signal_view[self._view_mode]
            self._on_view_signal(key, self._combos[key].currentText())

    def _on_view_signal(self, which: str, sig: str) -> None:
        if self._syncing or not sig:
            return
        options = PHANTOM_SIGNAL_OPTIONS if self._view_mode == "phantom" else SIM_SIGNAL_OPTIONS
        if sig not in options:
            return
        self._last_signal_view[self._view_mode] = which
        if self.sync_check.isChecked():
            self._syncing = True
            try:
                for k, cb in self._combos.items():
                    self._saved_signals[self._view_mode][k] = sig
                    if cb.currentText() != sig:
                        cb.blockSignals(True)
                        cb.setCurrentText(sig)
                        cb.blockSignals(False)
            finally:
                self._syncing = False
            self._render_all(fit_ascan_y=True)
            return

        self._saved_signals[self._view_mode][which] = sig
        if which == "a":
            self._render_ascan(fit_y=True)
        elif which == "b":
            self._render_bscan()
        elif which == "c":
            self._render_cscan()
        else:
            self._render_3d()

    def _on_vol3d_mode(self, idx: int) -> None:
        self.vol3d_widget.set_mode(idx)

    # --- Coupled View Range Synchronization ---
    def _on_ascan_xrange_changed(self) -> None:
        self._update_ascan_markers()
        self._on_view_range_changed("a")

    def _on_view_range_changed(self, source: str) -> None:
        if self._syncing_view_range or self._rendering or not self._has_active_data():
            return
        self._view_fitted = False
        vb_a = self.p_ascan.getViewBox()
        vb_b = self.p_bscan.getViewBox()
        vb_c = self.p_cscan.getViewBox()
        bx, bz = vb_b.viewRange()
        cx, cy = vb_c.viewRange()
        az, _ = vb_a.viewRange()
        new_x, new_y, new_z = compute_coupled_ranges(source, bx, bz, cx, cy, az, self._last_spans)

        self._syncing_view_range = True
        try:
            if source == "b":
                vb_a.setXRange(new_z[0], new_z[1], padding=0)
                vb_c.setRange(xRange=new_x, yRange=new_y, padding=0)
            elif source == "c":
                vb_b.setRange(xRange=new_x, yRange=new_z, padding=0)
                vb_a.setXRange(new_z[0], new_z[1], padding=0)
            elif source == "a":
                vb_b.setRange(xRange=new_x, yRange=new_z, padding=0)
                vb_c.setRange(xRange=new_x, yRange=new_y, padding=0)

            b_rng = vb_b.viewRange()
            c_rng = vb_c.viewRange()
            self._last_spans = (
                max(b_rng[0][1] - b_rng[0][0], 1e-6),
                max(c_rng[1][1] - c_rng[1][0], 1e-6),
                max(b_rng[1][1] - b_rng[1][0], 1e-6),
            )
        finally:
            self._syncing_view_range = False

        self.vol3d_widget.set_zoom_factor(self._full_spans[0] / max(self._last_spans[0], 1e-6))
        self._update_ascan_markers()

    def _apply_ig_axis_visibility(self, show_ig: bool) -> None:
        """Hide/show I(k) axis ticks, values, and titles without shifting A-line plot geometry."""
        pi_a = self.p_ascan.getPlotItem()
        color = "#ffcc4d" if show_ig else QColor(0, 0, 0, 0)
        opacity = 1.0 if show_ig else 0.0
        for ax_name in ("right", "top"):
            ax = pi_a.getAxis(ax_name)
            ax.setPen(color)
            ax.setTickPen(color)
            ax.setTextPen(color)
            ax.label.setOpacity(opacity)

    def _on_ascan_visibility_changed(self) -> None:
        vb_main = self.p_ascan.getViewBox()
        main_range = vb_main.viewRange()
        ig_range = self.ascan_ig_vb.viewRange()
        prev = self._syncing_view_range
        self._syncing_view_range = True
        try:
            vb_main.disableAutoRange()
            self.ascan_ig_vb.disableAutoRange()
            show_sig = self.ascan_sig_check.isChecked()
            show_ig = self.ascan_ig_check.isChecked()
            self.ascan_curve.setVisible(show_sig)
            self.ascan_overlay_curve.setVisible(show_sig and self._ascan_has_overlay)
            self.ascan_hline.setVisible(show_sig and self._ascan_sig_arr is not None)
            self.ascan_sig_dot.setVisible(show_sig and self._ascan_sig_arr is not None)
            self.ascan_ig_curve.setVisible(show_ig)
            self.ascan_ig_hline.setVisible(show_ig and self._ascan_ig_arr is not None)
            self.ascan_ig_dot.setVisible(show_ig and self._ascan_ig_arr is not None)
            self._apply_ig_axis_visibility(show_ig)
            vb_main.setRange(xRange=main_range[0], yRange=main_range[1], padding=0)
            self.ascan_ig_vb.setRange(xRange=ig_range[0], yRange=ig_range[1], padding=0)
        finally:
            self._syncing_view_range = prev

    def _sync_ascan_ig_vb(self) -> None:
        self.ascan_ig_vb.setGeometry(self.p_ascan.getViewBox().sceneBoundingRect())
        self._update_ascan_markers()

    def _update_ascan_markers(self) -> None:
        z_arr, sig_arr = self._ascan_z_arr, self._ascan_sig_arr
        if z_arr is None or sig_arr is None or len(z_arr) == 0:
            self.ascan_hline.setVisible(False)
            self.ascan_sig_dot.setVisible(False)
            self.ascan_ig_hline.setVisible(False)
            self.ascan_ig_dot.setVisible(False)
            return

        if self._active_is_sim():
            _, _, iz_p = self._oct_indices_from_active()
            iz_p = int(np.clip(iz_p, 0, len(z_arr) - 1))
        else:
            iz_p = int(np.clip(self._iz, 0, len(z_arr) - 1))

        z_pos, y_sig = float(z_arr[iz_p]), float(sig_arr[iz_p])
        prev_upd = self._updating_lines
        self._updating_lines = True
        try:
            self.ascan_zline.setVisible(True)
            self.ascan_zline.setPos(z_pos)
        finally:
            self._updating_lines = prev_upd

        show_sig = self.ascan_sig_check.isChecked()
        show_ig = self.ascan_ig_check.isChecked()
        self.ascan_hline.setPos(y_sig)
        self.ascan_sig_dot.setData([z_pos], [y_sig])
        self.ascan_hline.setVisible(show_sig)
        self.ascan_sig_dot.setVisible(show_sig)

        k_arr, ig_arr = self._ascan_k_arr, self._ascan_ig_arr
        if k_arr is not None and ig_arr is not None and len(k_arr) > 0:
            z_lo, z_hi = self.p_ascan.getViewBox().viewRange()[0]
            k_lo, k_hi = self.ascan_ig_vb.viewRange()[0]
            if abs(z_hi - z_lo) > 1e-9 and (z_hi - z_lo) > 1.5 and (z_lo - 1e-6 <= z_pos <= z_hi + 1e-6):
                frac = (z_pos - z_lo) / (z_hi - z_lo)
                k_target = k_lo + frac * (k_hi - k_lo)
            else:
                frac = iz_p / max(len(z_arr) - 1, 1)
                k_target = float(k_arr[0] + frac * (k_arr[-1] - k_arr[0]))
            ik = int(np.argmin(np.abs(k_arr - k_target)))
            k_pos, y_ig = float(k_arr[ik]), float(ig_arr[ik])
            self.ascan_ig_hline.setPos(y_ig)
            self.ascan_ig_dot.setData([k_pos], [y_ig])
            self.ascan_ig_hline.setVisible(show_ig)
            self.ascan_ig_dot.setVisible(show_ig)
        else:
            self.ascan_ig_hline.setVisible(False)
            self.ascan_ig_dot.setVisible(False)

    # --- Rendering ---
    def _render_all(self, *, fit_ascan_y: bool = False) -> None:
        if not self._has_active_data():
            return
        self._rendering = True
        try:
            self._update_coord_label()
            self._render_ascan(fit_y=fit_ascan_y)
            self._render_bscan()
            self._render_cscan()
            self._render_3d()
            self._update_crosshairs()
            for plot in self._pending_plots:
                plot.show()
            self._pending_plots.clear()
        finally:
            self._rendering = False

    def _update_coord_label(self) -> None:
        if not self._has_active_data():
            return
        z, y, x = self._active_3d_axes()
        ix = int(np.clip(self._ix, 0, len(x) - 1))
        iy = int(np.clip(self._iy, 0, len(y) - 1))
        iz = int(np.clip(self._iz, 0, len(z) - 1))
        self.coord_label.setText(
            f"A#{ix} (x={x[ix]:.0f} µm)  B#{iy} (y={y[iy]:.0f} µm)  C#{iz} (z={z[iz]:.0f} µm)"
        )

    def _update_crosshairs(self) -> None:
        if not self._has_active_data():
            return
        z_a, y_a, x_a = self._active_3d_axes()
        xv = float(x_a[int(np.clip(self._ix, 0, len(x_a) - 1))])
        yv = float(y_a[int(np.clip(self._iy, 0, len(y_a) - 1))])
        zv = float(z_a[int(np.clip(self._iz, 0, len(z_a) - 1))])

        self._update_ascan_markers()

        prev_upd = self._updating_lines
        self._updating_lines = True
        try:
            if len(x_a) > 1:
                xb = axis_span(x_a)
                self.bscan_vline.setBounds(xb)
                self.cscan_vline.setBounds(xb)
            if len(y_a) > 1:
                self.cscan_hline.setBounds(axis_span(y_a))
            else:
                self.cscan_hline.setBounds((None, None))
            if len(z_a) > 1:
                zb = axis_span(z_a)
                self.bscan_hline.setBounds(zb)
                self.ascan_zline.setBounds(zb)

            self.bscan_vline.setVisible(True)
            self.bscan_hline.setVisible(True)
            self.bscan_vline.setPos(xv)
            self.bscan_hline.setPos(zv)

            self.cscan_vline.setPos(xv)
            if self._bscan_has_multi_y():
                self.cscan_hline.setMovable(True)
                self.cscan_hline.setPos(yv)
            else:
                y_sim = float(self._result.y_um[0]) if (self._result is not None and len(self._result.y_um)) else yv
                self._iy = int(np.argmin(np.abs(y_a - y_sim)))
                self.cscan_hline.setMovable(False)
                self.cscan_hline.setPos(y_sim)
        finally:
            self._updating_lines = prev_upd

    def _update_cscan_header(self, r: SimulationResult | None) -> None:
        if r is None:
            self.p_cscan.setLabel("left", "y", units="µm")
            self.p_cscan.setTitle("")
        elif r.complex_oct.shape[0] == 1:
            self.p_cscan.setLabel("left", "y", units="µm")
            self.p_cscan.setTitle(
                "Single 2D B-scan (Ny=1 · set Ny>1 in Source for 3D C-scan)",
                color="#ffd166",
                size="9pt",
            )
        elif float(np.ptp(r.y_um)) <= 1e-6:
            self.p_cscan.setLabel("left", "Repeat frame")
            self.p_cscan.setTitle(
                "Repeated BM-scan at y=0 µm (set Ny>1 for 3D C-scan)",
                color="#ffd166",
                size="9pt",
            )
        else:
            self.p_cscan.setLabel("left", "y", units="µm")
            self.p_cscan.setTitle("")

    def _render_ascan(self, *, fit_y: bool = False) -> None:
        if not self._has_active_data():
            return
        sig = self.ascan_combo.currentText()
        show_sig = self.ascan_sig_check.isChecked()
        show_ig = self.ascan_ig_check.isChecked()
        pi_a = self.p_ascan.getPlotItem()
        has_overlay = False

        if self._active_is_sim():
            r = self._result
            assert r is not None
            z_sim = self._sim_z_axis(r)
            ix_o, iy_o, iz_o = self._oct_indices_from_active()
            ig_1d = r.interferogram[iy_o, :, ix_o]
            pi_a.setLabel("right", "Interferogram I(k)", color="#ffcc4d")
            self.ascan_ig_curve.setData(r.k_rad_um, ig_1d)
            self.p_ascan.setLabel("bottom", "Depth z", units="µm")
            if sig == "Intensity / Doppler Overlay":
                self.p_ascan.setLabel("left", "Structure (dB) / Doppler")
                sig_1d = r.structure_db[iy_o, :, ix_o]
                self.ascan_curve.setData(z_sim, sig_1d)
                fv_byx, _, _, _ = self._effective_flow()
                fv = fv_byx[iy_o, :, ix_o]
                scaled = -55.0 + 55.0 * np.clip(np.abs(fv) / self._flow_vmax(), 0.0, 1.0)
                self.ascan_overlay_curve.setData(z_sim, scaled)
                has_overlay = True
            else:
                fv_byx, signed, vmin, _ = self._effective_flow()
                vol, _, _, _, _ = extract_sim_volume(r, sig, fv_byx, signed, vmin, self._flow_vmax())
                self.p_ascan.setLabel("left", sig)
                sig_1d = vol[:, iy_o, ix_o]
                self.ascan_curve.setData(z_sim, sig_1d)
            self._ascan_z_arr, self._ascan_sig_arr = z_sim, sig_1d
            self._ascan_k_arr, self._ascan_ig_arr = r.k_rad_um, ig_1d
            self.ascan_zline.setPos(float(z_sim[iz_o]))
        else:
            ph = self._phantom
            assert ph is not None
            vol, _, _, _, _, _ = extract_phantom_volume(ph, sig)
            z, y, x = self._phantom_axes()
            ix = int(np.clip(self._ix, 0, len(x) - 1))
            iy = int(np.clip(self._iy, 0, len(y) - 1))
            iz = int(np.clip(self._iz, 0, len(z) - 1))
            if self._preview_spec is None:
                self._preview_spec = build_spectrum_grid(self._source_cfg)
            k_prev, ig_prev = compute_preview_interferogram(ph, self._preview_spec, ix, iy)
            sig_1d = vol[:, iy, ix]
            pi_a.setLabel("right", "Interferogram I(k) [preview]", color="#ffcc4d")
            self.ascan_ig_curve.setData(k_prev, ig_prev)
            self.p_ascan.setLabel("bottom", "Depth z", units="µm")
            self.p_ascan.setLabel("left", sig)
            self.ascan_curve.setData(z, sig_1d)
            self._ascan_z_arr, self._ascan_sig_arr = z, sig_1d
            self._ascan_k_arr, self._ascan_ig_arr = k_prev, ig_prev
            self.ascan_zline.setPos(float(z[iz]))

        self._ascan_has_overlay = has_overlay
        self.ascan_curve.setVisible(show_sig)
        self.ascan_overlay_curve.setVisible(show_sig and has_overlay)
        self.ascan_zline.setVisible(True)
        for ax_name in ("left", "bottom", "right", "top"):
            pi_a.showAxis(ax_name, show=True)
        self.ascan_ig_curve.setVisible(show_ig)
        self._apply_ig_axis_visibility(show_ig)

        prev = self._syncing_view_range
        self._syncing_view_range = True
        try:
            if fit_y and show_sig:
                self._fit_ascan_sig_y()
            if show_ig:
                self._fit_ig_vb_from_data()
        finally:
            self._syncing_view_range = prev

        self._sync_ascan_ig_vb()
        QTimer.singleShot(0, self._sync_ascan_ig_vb)

    def _range_key(self, signal):
        if signal == "Doppler" and self._result is not None:
            return (self._view_mode, signal, self._result.flow_method, self._result.flow_unit, self._result.flow_signed)
        return (self._view_mode, signal)

    def _levels(self, signal, default):
        return self._display_ranges.get(self._range_key(signal), default)

    def _edit_ranges(self):
        if not self._has_active_data():
            return
        entries = []
        if self._active_is_sim():
            flow, signed, vmin, _ = self._effective_flow()
            for signal in SIM_SIGNAL_OPTIONS:
                if signal == "Intensity / Doppler Overlay":
                    continue
                _, _, levels, diverging, _ = extract_sim_volume(
                    self._result, signal, flow, signed, vmin, self._flow_vmax()
                )
                label = signal
                if signal == "Doppler":
                    label = f"Flow · {self._result.flow_method or 'local PSM'} ({self._result.flow_unit or 'rad'})"
                entries.append((self._range_key(signal), label, levels, diverging))
        else:
            for signal in PHANTOM_SIGNAL_OPTIONS:
                if signal == "Tissue Labels":
                    continue
                _, _, levels, signed, _, _ = extract_phantom_volume(self._phantom, signal)
                label = signal if signal == "Heterogeneity" else signal + " (mm/s)"
                entries.append((self._range_key(signal), label, levels, signed))
        dialog = DisplayRanges(self, entries, self._display_ranges)
        if dialog.exec():
            for key in dialog.controls:
                self._display_ranges.pop(key, None)
            self._display_ranges.update(dialog.values)
            self._render_bscan()
            self._render_cscan()
            self._render_3d()
        dialog.deleteLater()

    def _overlay_ranges(self):
        _, signed, vmin, _ = self._effective_flow()
        vmax = self._flow_vmax()
        flow = (-vmax, vmax) if signed else (float(vmin or 0.0), vmax)
        return self._levels("Intensity (dB)", (-55.0, 0.0)), self._levels("Doppler", flow)

    def _render_bscan(self) -> None:
        if not self._has_active_data():
            return
        sig = self.bscan_combo.currentText()
        if not self._active_is_sim():
            ph = self._phantom
            assert ph is not None
            vol, lut, levels, _, _, _ = extract_phantom_volume(ph, sig)
            z, _, x = self._phantom_axes()
            iy_v = int(np.clip(self._iy, 0, vol.shape[1] - 1))
            self.img_bscan.setLookupTable(lut)
            self.img_bscan.setImage(vol[:, iy_v, :], autoLevels=False, levels=self._levels(sig, levels))
        elif sig == "Intensity / Doppler Overlay":
            r = self._result
            assert r is not None
            _, iy_o, _ = self._oct_indices_from_active()
            z, x = self._sim_z_axis(r), r.x_um
            fv_byx, signed, _, _ = self._effective_flow()
            db_range, flow_range = self._overlay_ranges()
            rgba = compose_structure_flow_rgba(
                r.structure_db[iy_o],
                fv_byx[iy_o],
                is_octa=(not signed),
                db_range=db_range,
                flow_range=flow_range,
            )
            self.img_bscan.setLookupTable(None)
            self.img_bscan.setImage(rgba, autoLevels=False, levels=(0, 255))
        else:
            r = self._result
            assert r is not None
            fv_byx, signed, vmin, _ = self._effective_flow()
            vol, lut, levels, _, _ = extract_sim_volume(r, sig, fv_byx, signed, vmin, self._flow_vmax())
            _, iy_o, _ = self._oct_indices_from_active()
            z, x = self._sim_z_axis(r), r.x_um
            self.img_bscan.setLookupTable(lut)
            self.img_bscan.setImage(vol[:, iy_o, :], autoLevels=False, levels=self._levels(sig, levels))

        self.p_bscan.setLabel("bottom", "x", units="µm")
        self.p_bscan.setLabel("left", "Depth z", units="µm")
        x0, x1 = axis_span(x)
        z0, z1 = axis_span(z)
        self.img_bscan.setRect(x0, z0, max(x1 - x0, 1.0), max(z1 - z0, 1.0))
        self._update_crosshairs()

    def _render_cscan(self) -> None:
        if not self._has_active_data():
            return
        sig = self.cscan_combo.currentText()
        mode = self.cscan_mode.currentIndex()

        if not self._active_is_sim():
            ph = self._phantom
            assert ph is not None
            self._update_cscan_header(None)
            vol, lut, levels, signed, _, _ = extract_phantom_volume(ph, sig)
            z_ax, y, x = self._phantom_axes()
            enface = project_cscan(vol, z_ax, self._iz, mode, self._roi_z, signed=signed)
            self.img_cscan.setLookupTable(lut)
            self.img_cscan.setImage(enface, autoLevels=False, levels=self._levels(sig, levels))
            x0, x1 = axis_span(x)
            y0, y1 = axis_span(y)
        elif sig == "Intensity / Doppler Overlay":
            r = self._result
            assert r is not None
            self._update_cscan_header(r)
            s_vol = r.structure_db.transpose(1, 0, 2)
            fv_byx, signed, _, _ = self._effective_flow()
            f_vol = fv_byx.transpose(1, 0, 2)
            z_ax, _, x = self._active_3d_axes()
            s_ef = project_cscan(s_vol, z_ax, self._iz, mode, self._roi_z, signed=False)
            f_ef = project_cscan(f_vol, z_ax, self._iz, mode, self._roi_z, signed=signed)
            db_range, flow_range = self._overlay_ranges()
            rgba = compose_structure_flow_rgba(
                s_ef, f_ef, is_octa=(not signed), db_range=db_range, flow_range=flow_range
            )
            self.img_cscan.setLookupTable(None)
            self.img_cscan.setImage(rgba, autoLevels=False, levels=(0, 255))
            x0, x1 = axis_span(x)
            y0, y1 = self._sim_y_extent(r)
        else:
            r = self._result
            assert r is not None
            self._update_cscan_header(r)
            fv_byx, signed_f, vmin, _ = self._effective_flow()
            vol, lut, levels, signed, _ = extract_sim_volume(r, sig, fv_byx, signed_f, vmin, self._flow_vmax())
            z_ax, _, x = self._active_3d_axes()
            enface = project_cscan(vol, z_ax, self._iz, mode, self._roi_z, signed=signed)
            self.img_cscan.setLookupTable(lut)
            self.img_cscan.setImage(enface, autoLevels=False, levels=self._levels(sig, levels))
            x0, x1 = axis_span(x)
            y0, y1 = self._sim_y_extent(r)

        self.img_cscan.setRect(x0, y0, max(x1 - x0, 1.0), max(y1 - y0, 1.0))

    def _render_3d(self) -> None:
        if not self._has_active_data():
            return
        sig = self.vol3d_combo.currentText()

        if not self._active_is_sim() and self._phantom is not None:
            vol, _, levels, signed, pv_cmap, is_labels = extract_phantom_volume(self._phantom, sig)
            z, y, x = self._phantom_axes()
            ix0, ix1 = roi_index_slice(x, self._roi_x, min_len=2)
            iy0, iy1 = roi_index_slice(y, self._roi_y, min_len=2)
            iz0, iz1 = roi_index_slice(z, self._roi_z, min_len=2)
            self._vol3d_crop_origin = (ix0, iy0, iz0)
            self.vol3d_widget.set_volume(
                vol[iz0:iz1, iy0:iy1, ix0:ix1],
                x_axis=x[ix0:ix1],
                y_axis=y[iy0:iy1],
                z_axis=z[iz0:iz1],
                cmap=pv_cmap,
                signed=signed,
                levels=self._levels(sig, levels),
                is_labels=is_labels,
                mode=self.vol3d_mode.currentIndex(),
                slice_idx=(self._ix - ix0, self._iy - iy0, self._iz - iz0),
            )
            return

        res = self._result
        assert res is not None
        z, y, x = self._active_3d_axes()
        ix0, ix1 = roi_index_slice(x, self._roi_x, min_len=2)
        y_roi = self._roi_repeat if self._uses_repeat_axis() else self._roi_y
        iy0, iy1 = roi_index_slice(y, y_roi, min_len=2)
        iz0, iz1 = roi_index_slice(z, self._roi_z, min_len=2)
        self._vol3d_crop_origin = (ix0, iy0, iz0)
        xc, yc, zc = x[ix0:ix1], y[iy0:iy1], z[iz0:iz1]

        fv_byx, signed_f, vmin, _ = self._effective_flow()
        vmax = self._flow_vmax()
        if sig == "Intensity / Doppler Overlay":
            s_vol = res.structure_db.transpose(1, 0, 2)
            f_vol = fv_byx.transpose(1, 0, 2)
            is_octa = not signed_f
            db_range, f_levels = self._overlay_ranges()
            self.vol3d_widget.set_volume(
                s_vol[iz0:iz1, iy0:iy1, ix0:ix1],
                x_axis=xc,
                y_axis=yc,
                z_axis=zc,
                cmap="gray",
                signed=False,
                levels=db_range,
                flow_vol_zyx=f_vol[iz0:iz1, iy0:iy1, ix0:ix1],
                flow_levels=f_levels,
                is_octa=is_octa,
                mode=self.vol3d_mode.currentIndex(),
                slice_idx=(self._ix - ix0, self._iy - iy0, self._iz - iz0),
            )
        else:
            vol, _, levels, signed, pv_cmap = extract_sim_volume(res, sig, fv_byx, signed_f, vmin, vmax)
            self.vol3d_widget.set_volume(
                vol[iz0:iz1, iy0:iy1, ix0:ix1],
                x_axis=xc,
                y_axis=yc,
                z_axis=zc,
                cmap=pv_cmap,
                signed=signed,
                levels=self._levels(sig, levels),
                mode=self.vol3d_mode.currentIndex(),
                slice_idx=(self._ix - ix0, self._iy - iy0, self._iz - iz0),
            )

    def _sync_3d_slice_idx(self) -> None:
        ox, oy, oz = self._vol3d_crop_origin
        self.vol3d_widget.set_slice_idx(self._ix - ox, self._iy - oy, self._iz - oz)

    # --- Mouse Click & Line Drag Handlers ---
    def _on_x_line_dragged(self, line: pg.InfiniteLine) -> None:
        if self._updating_lines or not self._has_active_data():
            return
        _, _, x = self._active_3d_axes()
        self._ix = int(np.argmin(np.abs(x - float(line.value()))))
        self._record_cursor_xyz()
        self._update_coord_label()
        self._render_ascan()
        self._update_crosshairs()
        self._sync_3d_slice_idx()

    def _on_y_line_dragged(self, line: pg.InfiniteLine) -> None:
        if self._updating_lines or not self._has_active_data():
            return
        if not self._bscan_has_multi_y():
            self._update_crosshairs()
            return
        _, y, _ = self._active_3d_axes()
        self._iy = int(np.argmin(np.abs(y - float(line.value()))))
        self._record_cursor_xyz()
        self._update_coord_label()
        self._render_ascan()
        self._render_bscan()
        self._update_crosshairs()
        self._sync_3d_slice_idx()

    def _on_z_line_dragged(self, line: pg.InfiniteLine) -> None:
        if self._updating_lines or not self._has_active_data():
            return
        z, _, _ = self._active_3d_axes()
        self._iz = int(np.argmin(np.abs(z - float(line.value()))))
        self._record_cursor_xyz()
        self._update_coord_label()
        self._render_cscan()
        self._update_crosshairs()
        self._sync_3d_slice_idx()

    def _on_ascan_clicked(self, event) -> None:
        if not self._has_active_data() or event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.scenePos()
        vb = self.p_ascan.getViewBox()
        if not vb.sceneBoundingRect().contains(pos):
            return
        z, _, _ = self._active_3d_axes()
        self._iz = int(np.argmin(np.abs(z - vb.mapSceneToView(pos).x())))
        self._record_cursor_xyz()
        self._update_coord_label()
        self._render_cscan()
        self._update_crosshairs()
        self._sync_3d_slice_idx()

    def _on_bscan_clicked(self, event) -> None:
        if not self._has_active_data() or event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.scenePos()
        vb = self.p_bscan.getViewBox()
        if not vb.sceneBoundingRect().contains(pos):
            return
        vb_pos = vb.mapSceneToView(pos)
        z, _, x = self._active_3d_axes()
        self._ix = int(np.argmin(np.abs(x - vb_pos.x())))
        self._iz = int(np.argmin(np.abs(z - vb_pos.y())))
        self._record_cursor_xyz()
        self._update_coord_label()
        self._render_ascan()
        self._render_cscan()
        self._update_crosshairs()
        self._sync_3d_slice_idx()

    def _on_cscan_clicked(self, event) -> None:
        if not self._has_active_data() or event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.scenePos()
        vb = self.p_cscan.getViewBox()
        if not vb.sceneBoundingRect().contains(pos):
            return
        vb_pos = vb.mapSceneToView(pos)
        _, y, x = self._active_3d_axes()
        self._ix = int(np.argmin(np.abs(x - vb_pos.x())))
        if self._bscan_has_multi_y():
            self._iy = int(np.argmin(np.abs(y - vb_pos.y())))
        elif self._result is not None and len(self._result.y_um):
            self._iy = int(np.argmin(np.abs(y - float(self._result.y_um[0]))))
        self._record_cursor_xyz()
        self._update_coord_label()
        self._render_ascan()
        self._render_bscan()
        self._update_crosshairs()
        self._sync_3d_slice_idx()
