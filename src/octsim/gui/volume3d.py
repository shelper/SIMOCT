"""Classical clinical OCT 3D viewer powered by PyVista / VTK (ThorImage / Cirrus style).

Supports:
  - Interactive desktop mode via pyvistaqt.QtInteractor
  - Headless offscreen test mode via pyvista.Plotter(off_screen=True) + QLabel
  - Modes: Cube Cutaway (default), Ortho Planes (A/B/C), 3D MIP, 3D Composite
  - Structure + Flow Overlay 3D fusion (translucent grayscale structure + colored flow)
  - Single B-scan (N_y = 1) embedded inside the 3D phantom volume at its true Y coordinate
  - Color-coded A (X), B (Y), C (Z) slice sliders synced bidirectionally with 2D quadrants
  - Normalized Cube (1:1:1) vs Physical (µm) aspect ratio toggle & camera preset buttons
"""

from __future__ import annotations

import os
from dataclasses import dataclass

os.environ.setdefault("QT_API", "pyside6")

import numpy as np
import pyvista as pv
from matplotlib.colors import ListedColormap
from PySide6 import QtWidgets as W
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap

from octsim.gui.widgets import compose_structure_flow_rgba, tissue_label_lut

RENDER_MODES = ["Cube Cutaway", "Ortho Planes (A/B/C)", "3D MIP", "3D Composite"]

COLOR_A = "#ff6b9d"  # A-Scan / X (Y-Z plane) — magenta
COLOR_B = "#56d9c3"  # B-Scan / Y (X-Z plane) — cyan
COLOR_C = "#f5a65b"  # C-Scan / Z (X-Y plane) — amber
BG_HEX = "#0e1723"


@dataclass
class EmbeddedBScan:
    """Simulated single B-scan (N_y = 1) embedded inside the 3D phantom volume."""

    image: np.ndarray            # float32 (Nz_oct, Nx_oct) OR uint8 RGBA (Nz_oct, Nx_oct, 4)
    y_um: float
    x_bounds: tuple[float, float]
    z_bounds: tuple[float, float]
    levels: tuple[float, float]
    cmap: str | ListedColormap
    is_rgba: bool = False


def _make_label_cmap() -> ListedColormap:
    lut = tissue_label_lut().astype(np.float32) / 255.0
    return ListedColormap(lut, name="simoct_labels")


def _make_doppler_cmap() -> ListedColormap:
    pos = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    colors = np.array(
        [
            [50, 140, 255],
            [18, 56, 130],
            [14, 20, 30],
            [155, 42, 32],
            [255, 110, 72],
        ],
        dtype=np.float32,
    ) / 255.0
    x = np.linspace(0.0, 1.0, 256)
    rgb = np.column_stack([np.interp(x, pos, colors[:, c]) for c in range(3)])
    return ListedColormap(np.clip(rgb, 0.0, 1.0), name="simoct_doppler")


LABEL_CMAP = _make_label_cmap()
DOPPLER_CMAP = _make_doppler_cmap()


def _to_image_data(
    vol_zyx: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    z_axis: np.ndarray,
    max_dim: int | None = None,
) -> tuple[pv.ImageData, tuple[int, int, int]]:
    """Convert (Nz, Ny, Nx) numpy array to VTK/PyVista ImageData in (X, Y, Z) point layout."""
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
) -> pv.PolyData:
    if plane == "x":
        pts = np.array([[pos, y0, z0], [pos, y1, z0], [pos, y1, z1], [pos, y0, z1], [pos, y0, z0]])
    elif plane == "y":
        pts = np.array([[x0, pos, z0], [x1, pos, z0], [x1, pos, z1], [x0, pos, z1], [x0, pos, z0]])
    else:
        pts = np.array([[x0, y0, pos], [x1, y0, pos], [x1, y1, pos], [x0, y1, pos], [x0, y0, pos]])
    return pv.lines_from_points(pts)


def _build_opacity_ramp(kind: str, opacity_scale: float, n: int = 256) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    scale = float(np.clip(opacity_scale, 0.05, 1.5))
    if kind == "signed":
        # V-shaped ramp: transparent near zero, opaque at +/- extremes
        dist = np.abs(t - 0.5) * 2.0
        op = (np.maximum(0.0, dist - 0.14) / 0.86) ** 1.1 * 0.90 * scale
    elif kind == "labels":
        op = np.full(n, 0.22 * scale, dtype=np.float32)
        op[0] = 0.0   # air transparent
        op[200] = min(1.0, 0.55 * scale)
        op[201] = min(1.0, 0.95 * scale)
    elif kind == "hot":
        op = (np.maximum(0.0, t - 0.12) / 0.88) ** 1.2 * 0.92 * scale
    elif kind == "struct_bg":
        # Translucent grayscale tissue background for Structure + Flow fusion
        op = (np.maximum(0.0, t - 0.20) / 0.80) ** 1.6 * 0.26 * scale
    else:
        # Classic OCT structural intensity ramp (noise floor transparent, bright layers opaque)
        op = (np.maximum(0.0, t - 0.18) / 0.82) ** 1.45 * 0.82 * scale
    return np.clip(op, 0.0, 1.0)


def _build_plane_mesh_rgba(
    rgba: np.ndarray,
    plane: str,
    pos: float,
    u_bounds: tuple[float, float],
    v_bounds: tuple[float, float],
) -> tuple[pv.PolyData, pv.Texture]:
    """Create a textured quad mesh in 3D space from a uint8 RGBA image (nv, nu, 4)."""
    u0, u1 = u_bounds
    v0, v1 = v_bounds
    if plane == "x":
        # u = y, v = z (rgba shape: (nz, ny, 4))
        corners = np.array([
            [pos, u0, v0], [pos, u1, v0],
            [pos, u0, v1], [pos, u1, v1],
        ], dtype=np.float64)
    elif plane == "y":
        # u = x, v = z (rgba shape: (nz, nx, 4))
        corners = np.array([
            [u0, pos, v0], [u1, pos, v0],
            [u0, pos, v1], [u1, pos, v1],
        ], dtype=np.float64)
    else:
        # u = x, v = y (rgba shape: (ny, nx, 4))
        corners = np.array([
            [u0, v0, pos], [u1, v0, pos],
            [u0, v1, pos], [u1, v1, pos],
        ], dtype=np.float64)

    faces = np.array([4, 0, 1, 3, 2], dtype=np.int64)
    mesh = pv.PolyData(corners, faces)
    # Map image row 0 (top/z0/y0) to t=1.0, row max to t=0.0 so texture matches VTK flip convention
    mesh.active_texture_coordinates = np.array(
        [[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]], dtype=np.float32
    )
    tex = pv.numpy_to_texture(np.ascontiguousarray(rgba, dtype=np.uint8))
    return mesh, tex


class PyVistaVolume3DWidget(W.QWidget):
    """Classical clinical OCT 3D viewer using PyVista with embedded A/B/C slice sliders."""

    slice_changed = Signal(int, int, int)  # (ix, iy, iz)

    def __init__(self, parent: W.QWidget | None = None) -> None:
        super().__init__(parent)
        self._offscreen = (
            W.QApplication.platformName() == "offscreen"
            or os.environ.get("QT_QPA_PLATFORM") == "offscreen"
        )
        self._closed = False
        self._blocking_sliders = False
        self._aspect_cube = True
        self._show_planes = True
        self._opacity = 0.85
        self._mode = 0  # 0=Cube Cutaway, 1=Ortho Planes, 2=MIP, 3=Composite
        self._camera_initialized = False

        # Current volume state
        self._vol_zyx: np.ndarray | None = None
        self._flow_vol_zyx: np.ndarray | None = None
        self._is_fusion = False
        self._is_octa = False
        self._is_labels = False
        self._signed = False
        self._levels = (-55.0, 0.0)
        self._flow_levels = (-1.0, 1.0)
        self._cmap: str | ListedColormap = "gray"
        self._x_axis = np.array([0.0, 100.0])
        self._y_axis = np.array([0.0, 100.0])
        self._z_axis = np.array([0.0, 100.0])
        self._embedded: EmbeddedBScan | None = None
        self._slice_idx = (0, 0, 0)  # (ix, iy, iz)

        # Cached downsampled PyVista volume grids (rebuilt only on set_volume)
        self._vol_grid: pv.ImageData | None = None
        self._flow_grid: pv.ImageData | None = None
        self._full_grid: pv.ImageData | None = None
        self._last_screenshot: np.ndarray | None = None

        # Debounce timer for heavy Cube Cutaway volume clipping while dragging sliders
        self._rebuild_timer = QTimer(self)
        self._rebuild_timer.setSingleShot(True)
        self._rebuild_timer.setInterval(35)
        self._rebuild_timer.timeout.connect(self.render_scene)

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

        cam_bar.addStretch(1)
        self.aspect_btn = W.QPushButton("Cube")
        self.aspect_btn.setCheckable(True)
        self.aspect_btn.setChecked(True)
        self.aspect_btn.setFixedHeight(22)
        self.aspect_btn.setToolTip("Toggle normalized 1:1:1 Cube aspect vs true Physical (µm) aspect")
        self.aspect_btn.toggled.connect(self._on_aspect_toggled)
        cam_bar.addWidget(self.aspect_btn)

        self.planes_check = W.QCheckBox("Planes")
        self.planes_check.setChecked(True)
        self.planes_check.toggled.connect(self._on_planes_toggled)
        cam_bar.addWidget(self.planes_check)

        cam_bar.addWidget(W.QLabel("α:"))
        self.opacity_slider = W.QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(10, 100)
        self.opacity_slider.setValue(85)
        self.opacity_slider.setFixedWidth(68)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        cam_bar.addWidget(self.opacity_slider)
        root.addLayout(cam_bar)

        # --- PyVista Canvas (interactive QtInteractor or offscreen Plotter + QLabel) ---
        if self._offscreen:
            self._plotter = pv.Plotter(off_screen=True, window_size=(480, 360))
            self._canvas = W.QLabel()
            self._canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._canvas.setStyleSheet(f"background:{BG_HEX};")
            self._canvas.setMinimumSize(200, 160)
            root.addWidget(self._canvas, 1)
        else:
            from pyvistaqt import QtInteractor

            self._plotter = QtInteractor(self)
            self._canvas = self._plotter.interactor
            root.addWidget(self._canvas, 1)

        self._plotter.set_background(BG_HEX)
        self._plotter.add_axes(color="#b6c6d9", xlabel="X", ylabel="Y", zlabel="Z")

        # --- Embedded Classical OCT A / B / C Slice Slider Bar ---
        slider_box = W.QWidget()
        slider_box.setStyleSheet("background:#15202d; border-top:1px solid #2b3d54;")
        sl_lay = W.QHBoxLayout(slider_box)
        sl_lay.setContentsMargins(6, 3, 6, 3)
        sl_lay.setSpacing(6)

        self.slider_a, self.label_a = self._make_axis_slider("A(X)", COLOR_A, "x")
        self.slider_b, self.label_b = self._make_axis_slider("B(Y)", COLOR_B, "y")
        self.slider_c, self.label_c = self._make_axis_slider("C(Z)", COLOR_C, "z")
        for tag, sld, lbl in (
            (f"<b style='color:{COLOR_A}'>A</b>", self.slider_a, self.label_a),
            (f"<b style='color:{COLOR_B}'>B</b>", self.slider_b, self.label_b),
            (f"<b style='color:{COLOR_C}'>C</b>", self.slider_c, self.label_c),
        ):
            sl_lay.addWidget(W.QLabel(tag))
            sl_lay.addWidget(sld, 1)
            sl_lay.addWidget(lbl)
        root.addWidget(slider_box)

    def _make_axis_slider(self, name: str, color: str, axis: str) -> tuple[W.QSlider, W.QLabel]:
        sld = W.QSlider(Qt.Orientation.Horizontal)
        sld.setRange(0, 0)
        sld.setStyleSheet(
            f"QSlider::handle:horizontal {{ background:{color}; width:10px; border-radius:4px; margin:-4px 0; }}"
        )
        sld.valueChanged.connect(lambda val, ax=axis: self._on_slider_moved(ax, val))
        lbl = W.QLabel(f"{name}: 0")
        lbl.setStyleSheet(f"color:{color}; font-family:monospace; font-size:10px;")
        lbl.setMinimumWidth(86)
        return sld, lbl

    # --- Public API ---
    def set_volume(
        self,
        vol_zyx: np.ndarray,
        *,
        x_axis: np.ndarray,
        y_axis: np.ndarray,
        z_axis: np.ndarray,
        cmap: str | ListedColormap,
        signed: bool,
        levels: tuple[float, float],
        is_labels: bool = False,
        flow_vol_zyx: np.ndarray | None = None,
        flow_levels: tuple[float, float] = (-1.0, 1.0),
        is_octa: bool = False,
        embedded_bscan: EmbeddedBScan | None = None,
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
        self._embedded = embedded_bscan

        if mode is not None:
            self._mode = mode

        # Build cached PyVista ImageData grids (volume capped ~160/axis for smooth 30+ FPS)
        self._vol_grid, _ = _to_image_data(self._vol_zyx, self._x_axis, self._y_axis, self._z_axis, max_dim=160)
        self._full_grid, _ = _to_image_data(self._vol_zyx, self._x_axis, self._y_axis, self._z_axis, max_dim=None)
        if self._flow_vol_zyx is not None:
            self._flow_grid, _ = _to_image_data(self._flow_vol_zyx, self._x_axis, self._y_axis, self._z_axis, max_dim=160)
        else:
            self._flow_grid = None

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
        self._sync_slider_widgets()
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
        self._sync_slider_widgets()
        self._schedule_render()

    def set_mode(self, mode: int) -> None:
        self._mode = int(mode)
        self.render_scene()

    def set_camera_preset(self, preset: str) -> None:
        if self._vol_grid is None or self._closed:
            return
        bounds = self._vol_grid.bounds
        cx = 0.5 * (bounds[0] + bounds[1])
        cy = 0.5 * (bounds[2] + bounds[3])
        cz = 0.5 * (bounds[4] + bounds[5])
        center = (cx, cy, cz)
        lx = max(bounds[1] - bounds[0], 1.0)
        ly = max(bounds[3] - bounds[2], 1.0)
        lz = max(bounds[5] - bounds[4], 1.0)
        scale = self._plotter.scale
        sx, sy, sz = scale[0], scale[1], scale[2]
        cx_s, cy_s, cz_s = cx * sx, cy * sy, cz * sz
        diag = float(np.sqrt((lx * sx) ** 2 + (ly * sy) ** 2 + (lz * sz) ** 2))
        dist = 1.65 * diag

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
        _ = center
        self._plotter.reset_camera_clipping_range()
        self._refresh_canvas()

    def get_last_screenshot(self) -> np.ndarray | None:
        return self._last_screenshot

    def cleanup(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._rebuild_timer.stop()
        try:
            self._plotter.close()
        except Exception:
            pass

    # --- Internal Slots ---
    def _sync_slider_widgets(self) -> None:
        if self._vol_zyx is None:
            return
        nz, ny, nx = self._vol_zyx.shape
        ix, iy, iz = self._slice_idx
        self._blocking_sliders = True
        try:
            self.slider_a.setRange(0, max(nx - 1, 0))
            self.slider_b.setRange(0, max(ny - 1, 0))
            self.slider_c.setRange(0, max(nz - 1, 0))
            self.slider_a.setValue(ix)
            self.slider_b.setValue(iy)
            self.slider_c.setValue(iz)
            self.slider_b.setEnabled(ny > 1)
            self._update_axis_labels()
        finally:
            self._blocking_sliders = False

    def _update_axis_labels(self) -> None:
        if self._vol_zyx is None:
            return
        nz, ny, nx = self._vol_zyx.shape
        ix, iy, iz = self._slice_idx
        xv = self._x_axis[min(ix, len(self._x_axis) - 1)]
        yv = self._y_axis[min(iy, len(self._y_axis) - 1)]
        zv = self._z_axis[min(iz, len(self._z_axis) - 1)]
        self.label_a.setText(f"{ix}/{max(nx - 1, 0)} ({xv:.0f})")
        self.label_b.setText(f"{iy}/{max(ny - 1, 0)} ({yv:.0f})")
        self.label_c.setText(f"{iz}/{max(nz - 1, 0)} ({zv:.0f})")

    def _on_slider_moved(self, axis: str, val: int) -> None:
        if self._blocking_sliders or self._vol_zyx is None:
            return
        ix, iy, iz = self._slice_idx
        if axis == "x":
            ix = val
        elif axis == "y":
            iy = val
        else:
            iz = val
        self._slice_idx = (ix, iy, iz)
        self._update_axis_labels()
        self.slice_changed.emit(ix, iy, iz)
        self._schedule_render()

    def _on_aspect_toggled(self, checked: bool) -> None:
        self._aspect_cube = checked
        self.aspect_btn.setText("Cube" if checked else "Phys")
        self._apply_aspect_scale()
        self.set_camera_preset("iso")

    def _on_planes_toggled(self, checked: bool) -> None:
        self._show_planes = checked
        self.render_scene()

    def _on_opacity_changed(self, val: int) -> None:
        self._opacity = val / 100.0
        self._schedule_render()

    def _schedule_render(self) -> None:
        if self._mode == 1 or self._offscreen:
            # Ortho Planes are instant (<15 ms); offscreen tests expect immediate update
            self.render_scene()
        else:
            self._rebuild_timer.start()

    def _apply_aspect_scale(self) -> None:
        if self._vol_grid is None:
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

    def _add_cut_planes_and_beam(
        self, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float,
        px: float, py: float, pz: float,
    ) -> None:
        p = self._plotter
        assert self._vol_zyx is not None
        ix, iy, iz = self._slice_idx
        nz, ny, nx = self._vol_zyx.shape
        ix = min(ix, nx - 1)
        iy = min(iy, ny - 1)
        iz = min(iz, nz - 1)

        if self._is_fusion and self._flow_vol_zyx is not None:
            # RGBA fused orthogonal slices
            s_a = self._vol_zyx[:, :, ix]
            f_a = self._flow_vol_zyx[:, :, ix]
            s_b = self._vol_zyx[:, iy, :]
            f_b = self._flow_vol_zyx[:, iy, :]
            s_c = self._vol_zyx[iz, :, :]
            f_c = self._flow_vol_zyx[iz, :, :]
            vmax_f = max(abs(self._flow_levels[0]), abs(self._flow_levels[1]))
            for s2d, f2d, plane, pos, ub, vb in (
                (s_a, f_a, "x", px, (y0, y1), (z0, z1)),
                (s_b, f_b, "y", py, (x0, x1), (z0, z1)),
                (s_c, f_c, "z", pz, (x0, x1), (y0, y1)),
            ):
                rgba = compose_structure_flow_rgba(
                    s2d, f2d, is_octa=self._is_octa, db_range=self._levels, flow_vmax=vmax_f
                )
                mesh, tex = _build_plane_mesh_rgba(rgba, plane, pos, ub, vb)
                p.add_mesh(mesh, texture=tex, lighting=False)
        else:
            grid = self._full_grid
            if grid is not None:
                for normal, origin in (
                    ((1, 0, 0), (px, py, pz)),
                    ((0, 1, 0), (px, py, pz)),
                    ((0, 0, 1), (px, py, pz)),
                ):
                    sl = grid.slice(normal=normal, origin=origin)
                    if sl.n_points > 0:
                        p.add_mesh(
                            sl,
                            scalars="signal",
                            cmap=self._cmap,
                            clim=self._levels,
                            show_scalar_bar=False,
                            lighting=False,
                            opacity=0.92 if self._mode == 1 else 0.96,
                        )

        # Color-coded plane borders (A magenta, B cyan, C amber)
        p.add_mesh(_rect_border_poly(x0, x1, y0, y1, z0, z1, "x", px), color=COLOR_A, line_width=2.0)
        p.add_mesh(_rect_border_poly(x0, x1, y0, y1, z0, z1, "y", py), color=COLOR_B, line_width=2.0)
        p.add_mesh(_rect_border_poly(x0, x1, y0, y1, z0, z1, "z", pz), color=COLOR_C, line_width=2.0)

        # Glowing vertical A-scan laser beam line at (x[ix], y[iy], z0..z1)
        beam = pv.Line((px, py, z0), (px, py, z1))
        p.add_mesh(beam, color="#ff9ec2", line_width=2.6)

    def _add_embedded_bscan(self) -> None:
        emb = self._embedded
        if emb is None:
            return
        p = self._plotter
        x0, x1 = emb.x_bounds
        z0, z1 = emb.z_bounds
        y_pos = emb.y_um
        if emb.is_rgba:
            mesh, tex = _build_plane_mesh_rgba(emb.image, "y", y_pos, (x0, x1), (z0, z1))
            p.add_mesh(mesh, texture=tex, lighting=False)
        else:
            nz, nx = emb.image.shape
            dx = (x1 - x0) / max(nx - 1, 1)
            dz = (z1 - z0) / max(nz - 1, 1)
            grid = pv.ImageData(dimensions=(nx, 1, nz), origin=(x0, y_pos, z0), spacing=(dx, 1.0, dz))
            grid.point_data["signal"] = np.ascontiguousarray(emb.image.T, dtype=np.float32).ravel(order="F")
            p.add_mesh(
                grid,
                scalars="signal",
                cmap=emb.cmap,
                clim=emb.levels,
                show_scalar_bar=False,
                lighting=False,
            )
        p.add_mesh(_rect_border_poly(x0, x1, y_pos, y_pos, z0, z1, "y", y_pos), color="#00f5d4", line_width=3.0)

    def render_scene(self) -> None:
        if self._closed or self._vol_grid is None or self._vol_zyx is None:
            return
        p = self._plotter
        saved_cam = p.camera_position if self._camera_initialized else None
        p.clear()
        p.set_background(BG_HEX)
        p.add_axes(color="#b6c6d9", xlabel="X", ylabel="Y", zlabel="Z")

        x0, x1, y0, y1, z0, z1 = self._vol_grid.bounds
        ix, iy, iz = self._slice_idx
        px = float(self._x_axis[min(ix, len(self._x_axis) - 1)])
        py = float(self._y_axis[min(iy, len(self._y_axis) - 1)])
        pz = float(self._z_axis[min(iz, len(self._z_axis) - 1)])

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

        if self._mode == 0:
            # --- Cube Cutaway: peel away (x < px, y < py, z < pz) octant ---
            vol_src = self._vol_grid
            sub = vol_src.clip_box(bounds=(px, x1, y0, y1, z0, z1), invert=False)
            # Use clean axis-aligned remaining volume by keeping cells with y >= py OR x >= px OR z >= pz
            try:
                clipped = vol_src.clip_box(bounds=(x0 - 1.0, px, y0 - 1.0, py, z0 - 1.0, pz), invert=True)
                if clipped.n_points > 0:
                    p.add_mesh(
                        clipped,
                        scalars="signal",
                        cmap=self._cmap,
                        clim=self._levels,
                        opacity=0.32 if self._is_fusion else (0.58 * self._opacity),
                        show_scalar_bar=False,
                        lighting=False,
                    )
                elif sub.n_points > 0:
                    p.add_mesh(
                        sub,
                        scalars="signal",
                        cmap=self._cmap,
                        clim=self._levels,
                        opacity=0.58 * self._opacity,
                        show_scalar_bar=False,
                        lighting=False,
                    )
            except Exception:
                pass
            if self._is_fusion and self._flow_grid is not None:
                p.add_volume(
                    self._flow_grid,
                    scalars="signal",
                    cmap="inferno" if self._is_octa else DOPPLER_CMAP,
                    clim=self._flow_levels,
                    opacity=flow_opacity,
                    blending="composite",
                    show_scalar_bar=False,
                    shade=False,
                )
            if self._show_planes:
                self._add_cut_planes_and_beam(x0, x1, y0, y1, z0, z1, px, py, pz)
        elif self._mode == 1:
            # --- Ortho Planes (A / B / C) ---
            self._add_cut_planes_and_beam(x0, x1, y0, y1, z0, z1, px, py, pz)
        else:
            # --- 3D MIP (2) or 3D Composite (3) ---
            blending = "maximum" if self._mode == 2 else "composite"
            p.add_volume(
                self._vol_grid,
                scalars="signal",
                cmap=self._cmap,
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
                    cmap="inferno" if self._is_octa else DOPPLER_CMAP,
                    clim=self._flow_levels,
                    opacity=flow_opacity,
                    blending=blending,
                    show_scalar_bar=False,
                    shade=False,
                )
            if self._show_planes:
                p.add_mesh(_rect_border_poly(x0, x1, y0, y1, z0, z1, "x", px), color=COLOR_A, line_width=1.4)
                p.add_mesh(_rect_border_poly(x0, x1, y0, y1, z0, z1, "y", py), color=COLOR_B, line_width=1.4)
                p.add_mesh(_rect_border_poly(x0, x1, y0, y1, z0, z1, "z", pz), color=COLOR_C, line_width=1.4)
                p.add_mesh(pv.Line((px, py, z0), (px, py, z1)), color="#ff9ec2", line_width=1.8)

        # Single B-scan (N_y = 1) embedded inside the 3D phantom volume
        if self._embedded is not None:
            self._add_embedded_bscan()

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
        if saved_cam is not None:
            p.camera_position = saved_cam
            p.reset_camera_clipping_range()
            self._refresh_canvas()
        else:
            self._camera_initialized = True
            self.set_camera_preset("iso")

    def _refresh_canvas(self) -> None:
        if self._closed:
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
            self._plotter.render()

    def closeEvent(self, event) -> None:
        self.cleanup()
        super().closeEvent(event)
