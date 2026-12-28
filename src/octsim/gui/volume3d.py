"""Volumetric OCT 3D viewer powered by PyVista / VTK.

Supports:
  - Interactive desktop mode via pyvistaqt.QtInteractor
  - Headless offscreen test mode via pyvista.Plotter(off_screen=True) + QLabel
  - Modes: 3D Composite (default), 3D MIP
  - Structure + Flow Overlay 3D fusion (translucent grayscale structure + colored flow)
  - Optional thin A/B/C guide overlay toggle
  - Normalized Cube (1:1:1) vs Physical (µm) aspect ratio toggle & camera preset buttons
"""

from __future__ import annotations

import contextlib
import os
from concurrent.futures import Executor
from typing import Any

os.environ.setdefault("QT_API", "pyside6")

import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtGui import QImage, QPixmap

from octsim.gui.widgets import tissue_label_lut

RENDER_MODES = ["3D Composite", "3D MIP"]

COLOR_A = "#ff3b8d"  # A-Scan / X (Y-Z plane) — vivid magenta
COLOR_B = "#00f5d4"  # B-Scan / Y (X-Z plane) — vivid cyan
COLOR_C = "#ffd166"  # C-Scan / Z (X-Y plane) — vivid yellow-amber
BG_HEX = "#0e1723"

# Lightweight string sentinels — resolved lazily to matplotlib ListedColormap only on first 3D render
LABEL_CMAP = "octsim_labels"
DOPPLER_CMAP = "octsim_doppler"

_PV_MOD: Any = None
_CMAP_CACHE: dict[str, Any] = {}


def _import_pv():
    """Lazily import pyvista and silence benign VTK EGL WARN messages once."""
    global _PV_MOD
    if _PV_MOD is None:
        try:
            import vtkmodules.vtkCommonCore as _vtk_core

            _vtk_core.vtkLogger.SetStderrVerbosity(_vtk_core.vtkLogger.VERBOSITY_ERROR)
        except Exception:
            pass
        import pyvista as pv

        _PV_MOD = pv
    return _PV_MOD


def _resolve_cmap(cmap: Any) -> Any:
    if not isinstance(cmap, str) or cmap not in (LABEL_CMAP, DOPPLER_CMAP):
        return cmap
    if cmap not in _CMAP_CACHE:
        from matplotlib.colors import ListedColormap

        if cmap == LABEL_CMAP:
            lut = tissue_label_lut().astype(np.float32) / 255.0
            _CMAP_CACHE[cmap] = ListedColormap(lut, name="octsim_labels")
        else:
            pos = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
            colors = (
                np.array(
                    [
                        [50, 140, 255],
                        [18, 56, 130],
                        [14, 20, 30],
                        [155, 42, 32],
                        [255, 110, 72],
                    ],
                    dtype=np.float32,
                )
                / 255.0
            )
            x = np.linspace(0.0, 1.0, 256)
            rgb = np.column_stack([np.interp(x, pos, colors[:, c]) for c in range(3)])
            _CMAP_CACHE[cmap] = ListedColormap(np.clip(rgb, 0.0, 1.0), name="octsim_doppler")
    return _CMAP_CACHE[cmap]


def _to_image_data(
    vol_zyx: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    z_axis: np.ndarray,
    max_dim: int | None = None,
) -> tuple[Any, tuple[int, int, int]]:
    """Convert (Nz, Ny, Nx) numpy array to VTK/PyVista ImageData in (X, Y, Z) point layout."""
    pv = _import_pv()
    nz, ny, nx = vol_zyx.shape
    sz = max(1, (nz + max_dim - 1) // max_dim) if max_dim else 1
    sy = max(1, (ny + max_dim - 1) // max_dim) if max_dim else 1
    sx = max(1, (nx + max_dim - 1) // max_dim) if max_dim else 1
    sub = vol_zyx[::sz, ::sy, ::sx]
    xs = x_axis[::sx]
    ys = y_axis[::sy]
    zs = z_axis[::sz]

    if sub.shape[1] == 1:
        sub = np.repeat(sub, 4, axis=1)
        y0 = float(ys[0])
        ys = np.linspace(y0 - 15.0, y0 + 15.0, 4, dtype=np.float64)

    nz_s, ny_s, nx_s = sub.shape
    x0 = float(xs[0])
    y0 = float(ys[0])
    z0 = float(zs[0])
    dx = float(xs[-1] - xs[0]) / max(nx_s - 1, 1) if nx_s > 1 else 10.0
    dy = float(ys[-1] - ys[0]) / max(ny_s - 1, 1) if ny_s > 1 else 10.0
    dz = float(zs[-1] - zs[0]) / max(nz_s - 1, 1) if nz_s > 1 else 10.0
    dx = max(dx, 1e-3)
    dy = max(dy, 1e-3)
    dz = max(dz, 1e-3)

    grid = pv.ImageData()
    grid.dimensions = (nx_s, ny_s, nz_s)
    grid.origin = (x0, y0, z0)
    grid.spacing = (dx, dy, dz)
    # Transpose (Nz, Ny, Nx) -> (Nx, Ny, Nz) then Fortran-ravel for VTK point ordering
    grid.point_data["signal"] = np.ascontiguousarray(sub.transpose(2, 1, 0), dtype=np.float32).ravel(order="F")
    return grid, (sz, sy, sx)


def _rect_border_poly(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, plane: str, pos: float
) -> Any:
    pv = _import_pv()
    if plane == "x":
        pts = np.array([[pos, y0, z0], [pos, y1, z0], [pos, y1, z1], [pos, y0, z1], [pos, y0, z0]])
    elif plane == "y":
        pts = np.array([[x0, pos, z0], [x1, pos, z0], [x1, pos, z1], [x0, pos, z1], [x0, pos, z0]])
    else:
        pts = np.array([[x0, y0, pos], [x1, y0, pos], [x1, y1, pos], [x0, y1, pos], [x0, y0, pos]])
    return pv.lines_from_points(pts)


def _build_opacity_ramp(kind: str, opacity_scale: float, n: int = 256) -> np.ndarray:
    """Return a uint8 [0, 255] opacity transfer array matching PyVista LookupTable(n_values=256)."""
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    scale = float(np.clip(opacity_scale, 0.05, 1.5))
    if kind == "signed":
        # V-shaped ramp: transparent near zero, opaque at +/- extremes
        dist = np.abs(t - 0.5) * 2.0
        op = (np.maximum(0.0, dist - 0.14) / 0.86) ** 1.1 * 0.88 * scale
    elif kind == "labels":
        op = np.full(n, 0.06 * scale, dtype=np.float32)
        op[0] = 0.0   # air transparent
        op[200] = min(1.0, 0.45 * scale)
        op[201] = min(1.0, 0.92 * scale)
    elif kind == "hot":
        op = (np.maximum(0.0, t - 0.12) / 0.88) ** 1.2 * 0.90 * scale
    elif kind == "struct_bg":
        # Translucent grayscale tissue background for Structure + Flow fusion
        op = (np.maximum(0.0, t - 0.22) / 0.78) ** 1.8 * 0.20 * scale
    else:
        # Classic OCT structural intensity ramp (noise floor transparent, bright layers opaque)
        op = (np.maximum(0.0, t - 0.18) / 0.82) ** 1.6 * 0.65 * scale
    # PyVista LookupTable.apply_opacity() copies length-256 arrays directly into uint8 RGBA
    # without multiplying by 255, so float [0, 1] values would truncate to 0.
    return np.round(np.clip(op, 0.0, 1.0) * 255.0).astype(np.uint8)


class PyVistaVolume3DWidget(W.QWidget):
    """Volumetric OCT 3D viewer using PyVista."""

    _imports_finished = Signal(str)

    def __init__(self, parent: W.QWidget | None = None) -> None:
        super().__init__(parent)
        self._offscreen = (
            W.QApplication.platformName() == "offscreen"
            or os.environ.get("QT_QPA_PLATFORM") == "offscreen"
        )
        self._closed = False
        self._loading = False
        self._imports_finished.connect(self._on_imports_finished)
        self._aspect_cube = True
        self._show_guides = True
        self._opacity = 0.85
        self._mode = 0  # 0=3D Composite, 1=3D MIP
        self._camera_frame: tuple[np.ndarray, float] | None = None
        self._zoom_level = 1.0

        # Current volume state
        self._vol_zyx: np.ndarray | None = None
        self._flow_vol_zyx: np.ndarray | None = None
        self._is_fusion = False
        self._is_octa = False
        self._is_labels = False
        self._signed = False
        self._levels = (-55.0, 0.0)
        self._flow_levels = (-1.0, 1.0)
        self._cmap: Any = "gray"
        self._x_axis = np.array([0.0, 100.0])
        self._y_axis = np.array([0.0, 100.0])
        self._z_axis = np.array([0.0, 100.0])
        self._slice_idx = (0, 0, 0)  # (ix, iy, iz)

        # Cached downsampled PyVista volume grids (rebuilt only on set_volume)
        self._vol_grid: Any = None
        self._flow_grid: Any = None
        self._last_screenshot: np.ndarray | None = None
        self._plotter: Any = None
        self._canvas: W.QWidget | None = None

        # Debounce timer for opacity updates
        self._rebuild_timer = QTimer(self)
        self._rebuild_timer.setSingleShot(True)
        self._rebuild_timer.setInterval(35)
        self._rebuild_timer.timeout.connect(self.render_scene)

        # Turntable auto-rotation timer
        self._spin_timer = QTimer(self)
        self._spin_timer.setInterval(35)
        self._spin_timer.timeout.connect(self._on_spin_step)

        self._build_ui()

    def _build_ui(self) -> None:
        root = W.QVBoxLayout(self)
        root.setContentsMargins(2, 2, 2, 2)
        root.setSpacing(2)

        # --- Compact top camera & rendering strip ---
        cam_bar = W.QHBoxLayout()
        cam_bar.setContentsMargins(4, 1, 4, 1)
        cam_bar.setSpacing(4)
        for label, preset in (("Iso", "iso"), ("Top", "top"), ("Front", "front"), ("Side", "side"), ("Reset", "reset")):
            btn = W.QPushButton(label)
            btn.setFixedHeight(22)
            btn.setStyleSheet("padding:1px 6px; font-size:11px;")
            btn.clicked.connect(lambda _=False, p=preset: self.set_camera_preset(p))
            cam_bar.addWidget(btn)

        self.spin_btn = W.QPushButton("↻ Spin")
        self.spin_btn.setCheckable(True)
        self.spin_btn.setChecked(False)
        self.spin_btn.setFixedHeight(22)
        self.spin_btn.setStyleSheet("padding:1px 6px; font-size:11px;")
        self.spin_btn.setToolTip("Toggle continuous turntable rotation around the 3D volume")
        self.spin_btn.toggled.connect(self._on_spin_toggled)
        cam_bar.addWidget(self.spin_btn)

        cam_bar.addStretch(1)
        self.aspect_btn = W.QPushButton("Cube")
        self.aspect_btn.setCheckable(True)
        self.aspect_btn.setChecked(True)
        self.aspect_btn.setFixedHeight(22)
        self.aspect_btn.setToolTip("Toggle normalized 1:1:1 Cube aspect vs true Physical (µm) aspect")
        self.aspect_btn.toggled.connect(self._on_aspect_toggled)
        cam_bar.addWidget(self.aspect_btn)

        self.guides_check = W.QCheckBox("Lines")
        self.guides_check.setChecked(True)
        self.guides_check.setToolTip("Show high-contrast A/B/C section indication lines inside the 3D volume")
        self.guides_check.toggled.connect(self._on_guides_toggled)
        cam_bar.addWidget(self.guides_check)

        cam_bar.addWidget(W.QLabel("α:"))
        self.opacity_slider = W.QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(10, 100)
        self.opacity_slider.setValue(85)
        self.opacity_slider.setFixedWidth(68)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        cam_bar.addWidget(self.opacity_slider)
        root.addLayout(cam_bar)

        # --- Deferred PyVista Canvas host (placeholder shown immediately on startup) ---
        self._canvas_host = W.QWidget()
        self._canvas_stack = W.QStackedLayout(self._canvas_host)
        self._canvas_stack.setContentsMargins(0, 0, 0, 0)
        self._placeholder = W.QLabel("Initializing 3D view…")
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setStyleSheet(f"background:{BG_HEX}; color:#7e95ad;")
        self._placeholder.setMinimumSize(200, 160)
        self._canvas_stack.addWidget(self._placeholder)
        root.addWidget(self._canvas_host, 1)

        if not self._offscreen:
            # The first QOpenGLWidget changes the top-level surface type. Reserve
            # it before show() so adding the interactor cannot remap the window.
            from PySide6.QtOpenGLWidgets import QOpenGLWidget

            self._gl_reservation = QOpenGLWidget(self._canvas_host)
            self._gl_reservation.hide()

    def preload(self, executor: Executor) -> None:
        """Import the plotting stack off-thread. Qt and GL objects stay on the GUI thread."""
        self._loading = True

        def _load() -> None:
            try:
                _import_pv()
                import pyvista.plotting  # noqa: F401
            except Exception as exc:
                self._imports_finished.emit(str(exc))
            else:
                self._imports_finished.emit("")

        executor.submit(_load)

    @Slot(str)
    def _on_imports_finished(self, error: str) -> None:
        if self._closed:
            return
        if error:
            self._placeholder.setText("3D view unavailable")
            self._placeholder.setToolTip(error)
            return
        self._loading = False
        self.render_scene()

    def ensure_plotter(self) -> None:
        """Lazily import PyVista/VTK/pyvistaqt and mount the 3D plotter widget."""
        if self._plotter is not None or self._closed:
            return
        pv = _import_pv()
        if self._offscreen:
            self._plotter = pv.Plotter(off_screen=True, window_size=(480, 360))
            canvas = W.QLabel()
            canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
            canvas.setStyleSheet(f"background:{BG_HEX};")
            canvas.setMinimumSize(200, 160)
            self._canvas = canvas
        else:
            from pyvistaqt import QtInteractor

            self._plotter = QtInteractor(self._canvas_host)
            self._canvas = self._plotter.interactor

        self._canvas_stack.addWidget(self._canvas)
        self._plotter.suppress_rendering = not self._offscreen
        self._plotter.set_background(BG_HEX)

    # --- Public API ---
    def set_volume(
        self,
        vol_zyx: np.ndarray,
        *,
        x_axis: np.ndarray,
        y_axis: np.ndarray,
        z_axis: np.ndarray,
        cmap: Any,
        signed: bool,
        levels: tuple[float, float],
        is_labels: bool = False,
        flow_vol_zyx: np.ndarray | None = None,
        flow_levels: tuple[float, float] = (-1.0, 1.0),
        is_octa: bool = False,
        mode: int | None = None,
        slice_idx: tuple[int, int, int] | None = None,
    ) -> None:
        self._vol_zyx = np.ascontiguousarray(vol_zyx, dtype=np.float32)
        self._flow_vol_zyx = (
            np.ascontiguousarray(flow_vol_zyx, dtype=np.float32)
            if flow_vol_zyx is not None
            else None
        )
        self._is_fusion = self._flow_vol_zyx is not None
        self._is_octa = is_octa
        self._is_labels = is_labels
        self._signed = signed
        self._levels = (float(levels[0]), float(levels[1]))
        self._flow_levels = (float(flow_levels[0]), float(flow_levels[1]))
        self._cmap = cmap
        self._x_axis = np.asarray(x_axis, dtype=np.float64)
        self._y_axis = np.asarray(y_axis, dtype=np.float64)
        self._z_axis = np.asarray(z_axis, dtype=np.float64)

        if mode is not None:
            self._mode = mode

        # While VTK loads, retain only the latest volume and slice selection.
        self._vol_grid = self._flow_grid = None

        nz, ny, nx = self._vol_zyx.shape
        if slice_idx is not None:
            ix, iy, iz = slice_idx
        else:
            ix, iy, iz = self._slice_idx
        self._slice_idx = (
            int(np.clip(ix, 0, max(nx - 1, 0))),
            int(np.clip(iy, 0, max(ny - 1, 0))),
            int(np.clip(iz, 0, max(nz - 1, 0))),
        )
        self.render_scene()

    def set_slice_idx(self, ix: int, iy: int, iz: int) -> None:
        if self._vol_zyx is None:
            return
        nz, ny, nx = self._vol_zyx.shape
        new_idx = (
            int(np.clip(ix, 0, max(nx - 1, 0))),
            int(np.clip(iy, 0, max(ny - 1, 0))),
            int(np.clip(iz, 0, max(nz - 1, 0))),
        )
        if new_idx == self._slice_idx:
            return
        self._slice_idx = new_idx
        if self._show_guides:
            self._update_guide_actors()
            self._refresh_canvas()

    def set_mode(self, mode: int) -> None:
        self._mode = int(mode)
        self.render_scene()

    def set_camera_preset(self, preset: str) -> None:
        if self._plotter is None or self._vol_grid is None or self._closed:
            return
        if self._camera_frame is None:
            return
        center, diagonal = self._camera_frame
        cx_s, cy_s, cz_s = center
        dist = 1.65 * diagonal

        if preset in ("iso", "reset"):
            self._plotter.camera_position = [
                (cx_s + 0.72 * dist, cy_s - 0.85 * dist, cz_s - 0.55 * dist),
                (cx_s, cy_s, cz_s),
                (0.0, 0.0, -1.0),
            ]
        elif preset == "top":  # C-scan en-face looking downward (+Z)
            self._plotter.camera_position = [
                (cx_s, cy_s, cz_s - dist),
                (cx_s, cy_s, cz_s),
                (0.0, -1.0, 0.0),
            ]
        elif preset == "front":  # B-scan X-Z view looking along +Y
            self._plotter.camera_position = [
                (cx_s, cy_s - dist, cz_s),
                (cx_s, cy_s, cz_s),
                (0.0, 0.0, -1.0),
            ]
        elif preset == "side":  # A-scan / Y-Z view looking along -X
            self._plotter.camera_position = [
                (cx_s + dist, cy_s, cz_s),
                (cx_s, cy_s, cz_s),
                (0.0, 0.0, -1.0),
            ]
        self._zoom_level = 1.0
        self._plotter.reset_camera_clipping_range()
        self._refresh_canvas()

    def fit_view(self) -> None:
        self.set_camera_preset("reset")

    def set_zoom_factor(self, zoom_level: float) -> None:
        target = float(np.clip(zoom_level, 0.15, 20.0))
        if self._plotter is None or self._closed or self._vol_grid is None:
            self._zoom_level = target
            return
        ratio = target / max(self._zoom_level, 1e-6)
        if abs(ratio - 1.0) < 1e-3:
            return
        pos, focal, view_up = self._plotter.camera_position
        p_arr = np.asarray(pos, dtype=np.float64)
        f_arr = np.asarray(focal, dtype=np.float64)
        new_pos = tuple((f_arr + (p_arr - f_arr) / ratio).tolist())
        self._plotter.camera_position = [new_pos, focal, view_up]
        self._zoom_level = target
        self._plotter.reset_camera_clipping_range()
        self._refresh_canvas()

    def rotate_camera(self, azimuth_deg: float = 0.0, elevation_deg: float = 0.0) -> None:
        if self._plotter is None or self._closed or self._vol_grid is None:
            return
        if azimuth_deg:
            self._plotter.camera.azimuth += azimuth_deg
        if elevation_deg:
            self._plotter.camera.elevation += elevation_deg
        self._plotter.reset_camera_clipping_range()
        self._refresh_canvas()

    def get_last_screenshot(self) -> np.ndarray | None:
        return self._last_screenshot

    def cleanup(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._rebuild_timer.stop()
        self._spin_timer.stop()
        if self._plotter is not None:
            with contextlib.suppress(Exception):
                self._plotter.close()
            self._plotter = None

    # --- Internal Slots ---
    def _on_spin_toggled(self, checked: bool) -> None:
        if checked:
            self._spin_timer.start()
        else:
            self._spin_timer.stop()

    def _on_spin_step(self) -> None:
        self.rotate_camera(azimuth_deg=1.5)

    def _on_aspect_toggled(self, checked: bool) -> None:
        self._aspect_cube = checked
        self.aspect_btn.setText("Cube" if checked else "Phys")
        self._apply_aspect_scale()
        self.set_camera_preset("iso")

    def _on_guides_toggled(self, checked: bool) -> None:
        self._show_guides = checked
        self._update_guide_actors()
        self._refresh_canvas()

    def _on_opacity_changed(self, val: int) -> None:
        self._opacity = val / 100.0
        self._schedule_render()

    def _schedule_render(self) -> None:
        if self._offscreen:
            self.render_scene()
        else:
            self._rebuild_timer.start()

    def _apply_aspect_scale(self) -> None:
        if self._plotter is None or self._vol_grid is None:
            return
        b = self._vol_grid.bounds
        if self._aspect_cube:
            lx = max(b[1] - b[0], 1.0)
            ly = max(b[3] - b[2], 1.0)
            lz = max(b[5] - b[4], 1.0)
            ref = max(lx, ly, lz)
            self._plotter.set_scale(ref / lx, ref / ly, ref / lz)
        else:
            self._plotter.set_scale(1.0, 1.0, 1.0)
        bounds = np.asarray(b).reshape(3, 2)
        scale = np.asarray(self._plotter.scale)
        center = bounds.mean(axis=1) * scale
        diagonal = float(np.linalg.norm(np.ptp(bounds, axis=1) * scale))
        self._camera_frame = center, max(diagonal, 1e-6)

    def _update_guide_actors(self) -> None:
        names = ("guide_a", "guide_b", "guide_c", "guide_beam", "guide_pt")
        if self._plotter is None or self._closed or self._vol_grid is None:
            return
        pv = _import_pv()
        p = self._plotter
        if not self._show_guides:
            for name in names:
                p.remove_actor(name, render=False)
            return
        x0, x1, y0, y1, z0, z1 = self._vol_grid.bounds
        ix, iy, iz = self._slice_idx
        px = float(self._x_axis[min(ix, len(self._x_axis) - 1)])
        py = float(self._y_axis[min(iy, len(self._y_axis) - 1)])
        pz = float(self._z_axis[min(iz, len(self._z_axis) - 1)])
        p.add_mesh(_rect_border_poly(x0, x1, y0, y1, z0, z1, "x", px), name="guide_a", color=COLOR_A, line_width=3.0, reset_camera=False)
        p.add_mesh(_rect_border_poly(x0, x1, y0, y1, z0, z1, "y", py), name="guide_b", color=COLOR_B, line_width=3.2, reset_camera=False)
        p.add_mesh(_rect_border_poly(x0, x1, y0, y1, z0, z1, "z", pz), name="guide_c", color=COLOR_C, line_width=3.0, reset_camera=False)
        p.add_mesh(pv.Line((px, py, z0), (px, py, z1)), name="guide_beam", color=COLOR_A, line_width=4.0, reset_camera=False)
        p.add_mesh(
            pv.PolyData(np.array([[px, py, pz]], dtype=np.float64)),
            name="guide_pt",
            color="#ffffff",
            point_size=10,
            render_points_as_spheres=True,
            reset_camera=False,
        )

    def render_scene(self) -> None:
        if self._closed or self._loading or self._vol_zyx is None:
            return
        if self._vol_grid is None:
            axes = self._x_axis, self._y_axis, self._z_axis
            self._vol_grid, _ = _to_image_data(self._vol_zyx, *axes, max_dim=160)
            if self._flow_vol_zyx is not None:
                self._flow_grid, _ = _to_image_data(self._flow_vol_zyx, *axes, max_dim=160)
        self.ensure_plotter()
        if self._plotter is None:
            return
        pv = _import_pv()
        p = self._plotter
        # Capture the live camera (including mouse rotation, pan and dolly) relative
        # to the previous volume. Phantom and OCT grids have different extents.
        previous_frame = self._camera_frame
        if previous_frame is not None:
            old_center, old_diagonal = previous_frame
            position, focal, up = p.camera_position
            relative = (np.asarray([position, focal]) - old_center) / old_diagonal
        prev_sup = p.suppress_rendering
        p.suppress_rendering = True
        try:
            p.clear()
            p.set_background(BG_HEX)
            p.add_axes(color="#b6c6d9", xlabel="X", ylabel="Y", zlabel="Z")

            x0, x1, y0, y1, z0, z1 = self._vol_grid.bounds

            # Outer bounding wireframe cube
            box = pv.Box(bounds=(x0, x1, y0, y1, z0, z1))
            p.add_mesh(box.extract_feature_edges(), color="#5d7894", line_width=1.2)

            # Opacity transfer functions
            if self._is_labels:
                op_kind = "labels"
            elif self._is_fusion:
                op_kind = "struct_bg"
            elif self._signed:
                op_kind = "signed"
            elif self._cmap == "inferno":
                op_kind = "hot"
            else:
                op_kind = "intensity"

            vol_opacity = _build_opacity_ramp(op_kind, self._opacity)
            flow_opacity = _build_opacity_ramp("hot" if self._is_octa else "signed", min(1.3, self._opacity * 1.15))

            # Pure volumetric rendering: 3D Composite (0) or 3D MIP (1)
            blending = "maximum" if self._mode == 1 else "composite"
            p.add_volume(
                self._vol_grid,
                scalars="signal",
                cmap=_resolve_cmap(self._cmap),
                clim=self._levels,
                opacity=vol_opacity,
                blending=blending,
                show_scalar_bar=False,
                shade=False,
            )
            if self._is_fusion and self._flow_grid is not None:
                p.add_volume(
                    self._flow_grid,
                    scalars="signal",
                    cmap="inferno" if self._is_octa else _resolve_cmap(DOPPLER_CMAP),
                    clim=self._flow_levels,
                    opacity=flow_opacity,
                    blending=blending,
                    show_scalar_bar=False,
                    shade=False,
                )
            self._update_guide_actors()

            # Subtle physical µm axis labels on bounding box
            p.show_bounds(
                bounds=(x0, x1, y0, y1, z0, z1),
                grid=False,
                location="outer",
                xtitle="x (µm)",
                ytitle="y (µm)",
                ztitle="z (µm)",
                color="#8ea4bc",
                font_size=8,
                n_xlabels=3,
                n_ylabels=3,
                n_zlabels=3,
            )

            self._apply_aspect_scale()
        finally:
            p.suppress_rendering = prev_sup

        if previous_frame is not None and self._camera_frame is not None:
            center, diagonal = self._camera_frame
            position, focal = center + relative * diagonal
            p.camera_position = [tuple(position), tuple(focal), up]
            p.reset_camera_clipping_range()
            self._refresh_canvas()
        else:
            self.set_camera_preset("iso")

        # Expose a populated scene, never the empty VTK framebuffer.
        if self._canvas_stack.currentWidget() is self._placeholder:
            p.suppress_rendering = False
            self._canvas_stack.setCurrentWidget(self._canvas)

    def _refresh_canvas(self) -> None:
        if self._closed or self._plotter is None or self._canvas is None:
            return
        if self._offscreen:
            img = self._plotter.screenshot(return_img=True)
            self._last_screenshot = img
            if img is not None and img.size > 0:
                h, w, ch = img.shape
                qimg = QImage(img.data, w, h, w * ch, QImage.Format.Format_RGB888).copy()
                pix = QPixmap.fromImage(qimg)
                if self._canvas.width() > 20 and self._canvas.height() > 20:
                    pix = pix.scaled(
                        self._canvas.size(),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                self._canvas.setPixmap(pix)
        else:
            if not self._canvas.isVisible():
                return
            self._plotter.render()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._offscreen and not self._closed and self._plotter is not None:
            self._plotter.suppress_rendering = False
            QTimer.singleShot(0, self._refresh_canvas)

    def closeEvent(self, event) -> None:
        self.cleanup()
        super().closeEvent(event)
