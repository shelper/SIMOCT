"""Numba-accelerated interactive 3D volume raymarcher & ortho-slice viewer (zero OpenGL deps)."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from numba import njit, prange
from PySide6.QtCore import Qt


@njit(cache=True)
def _trilinear(vol: np.ndarray, iz: float, iy: float, ix: float) -> float:
    nz, ny, nx = vol.shape
    z0 = int(math.floor(iz))
    y0 = int(math.floor(iy))
    x0 = int(math.floor(ix))
    if z0 < 0:
        z0 = 0
    elif z0 >= nz - 1:
        z0 = max(0, nz - 2)
    if y0 < 0:
        y0 = 0
    elif y0 >= ny - 1:
        y0 = max(0, ny - 2)
    if x0 < 0:
        x0 = 0
    elif x0 >= nx - 1:
        x0 = max(0, nx - 2)
    z1 = min(z0 + 1, nz - 1)
    y1 = min(y0 + 1, ny - 1)
    x1 = min(x0 + 1, nx - 1)
    fz = iz - z0
    fy = iy - y0
    fx = ix - x0
    if fz < 0.0:
        fz = 0.0
    elif fz > 1.0:
        fz = 1.0
    if fy < 0.0:
        fy = 0.0
    elif fy > 1.0:
        fy = 1.0
    if fx < 0.0:
        fx = 0.0
    elif fx > 1.0:
        fx = 1.0

    c000 = vol[z0, y0, x0]
    c001 = vol[z0, y0, x1]
    c010 = vol[z0, y1, x0]
    c011 = vol[z0, y1, x1]
    c100 = vol[z1, y0, x0]
    c101 = vol[z1, y0, x1]
    c110 = vol[z1, y1, x0]
    c111 = vol[z1, y1, x1]

    c00 = c000 * (1.0 - fx) + c001 * fx
    c01 = c010 * (1.0 - fx) + c011 * fx
    c10 = c100 * (1.0 - fx) + c101 * fx
    c11 = c110 * (1.0 - fx) + c111 * fx
    c0 = c00 * (1.0 - fy) + c01 * fy
    c1 = c10 * (1.0 - fy) + c11 * fy
    return c0 * (1.0 - fz) + c1 * fz


@njit(cache=True)
def _basis_vectors(azim_rad: float, elev_rad: float) -> tuple[
    float, float, float,
    float, float, float,
    float, float, float,
]:
    """Return camera right (R), up (U), and forward-into-scene (F) unit vectors in (x, y, z)."""
    ca = math.cos(azim_rad)
    sa = math.sin(azim_rad)
    ce = math.cos(elev_rad)
    se = math.sin(elev_rad)
    # Camera sits at direction (-F) looking at origin; z points downward in OCT so flip up
    rx, ry, rz = -sa, ca, 0.0
    fx, fy, fz = -ca * ce, -sa * ce, se
    # U = R x F (orthonormal screen-up)
    ux = ry * fz - rz * fy
    uy = rz * fx - rx * fz
    uz = rx * fy - ry * fx
    return rx, ry, rz, ux, uy, uz, fx, fy, fz


@njit(parallel=True, cache=True)
def render_volume_3d(
    vol_zyx: np.ndarray,
    azim_rad: float,
    elev_rad: float,
    zoom: float,
    mode: int,
    signed: bool,
    vmin: float,
    vmax: float,
    slice_ix: int,
    slice_iy: int,
    slice_iz: int,
    out_size: int = 240,
) -> np.ndarray:
    """Render a 3D float32 volume (Nz, Ny, Nx) using orthographic raymarching.

    mode:
      0 = MIP (max-abs signed projection if signed=True)
      1 = Soft alpha front-to-back compositing
      2 = Intersecting orthogonal planes at (slice_ix, slice_iy, slice_iz)
    """
    nz, ny, nx = vol_zyx.shape
    out = np.full((out_size, out_size), np.nan, dtype=np.float32)
    rx, ry, rz, ux, uy, uz, fx, fy, fz = _basis_vectors(azim_rad, elev_rad)

    # Normalized cube [-0.5, 0.5]^3
    scale = 1.65 / max(zoom, 0.2)
    inv_span = 1.0 / max(vmax - vmin, 1e-6)
    abs_max = max(max(abs(vmin), abs(vmax)), 1e-6)

    sx_n = (slice_ix / max(nx - 1, 1)) - 0.5 if nx > 1 else 0.0
    sy_n = (slice_iy / max(ny - 1, 1)) - 0.5 if ny > 1 else 0.0
    sz_n = (slice_iz / max(nz - 1, 1)) - 0.5 if nz > 1 else 0.0

    # Small tolerance so thin 1-slice slabs are cleanly intersected
    t_slab = 0.018
    n_steps = 128

    for py in prange(out_size):
        v = (0.5 - (py + 0.5) / out_size) * scale
        for px in range(out_size):
            u = ((px + 0.5) / out_size - 0.5) * scale
            ox = u * rx + v * ux
            oy = u * ry + v * uy
            oz = u * rz + v * uz

            # Ray: p(t) = o + t * f intersecting cube [-0.5, 0.5]^3
            tmin = -1e9
            tmax = 1e9
            if abs(fx) > 1e-8:
                t1 = (-0.5 - ox) / fx
                t2 = (0.5 - ox) / fx
                if t1 > t2:
                    t1, t2 = t2, t1
                if t1 > tmin:
                    tmin = t1
                if t2 < tmax:
                    tmax = t2
            elif ox < -0.5 or ox > 0.5:
                continue

            if abs(fy) > 1e-8:
                t1 = (-0.5 - oy) / fy
                t2 = (0.5 - oy) / fy
                if t1 > t2:
                    t1, t2 = t2, t1
                if t1 > tmin:
                    tmin = t1
                if t2 < tmax:
                    tmax = t2
            elif oy < -0.5 or oy > 0.5:
                continue

            if abs(fz) > 1e-8:
                t1 = (-0.5 - oz) / fz
                t2 = (0.5 - oz) / fz
                if t1 > t2:
                    t1, t2 = t2, t1
                if t1 > tmin:
                    tmin = t1
                if t2 < tmax:
                    tmax = t2
            elif oz < -0.5 or oz > 0.5:
                continue

            if tmax <= tmin:
                continue

            if mode == 2:
                # Closest valid intersection with any of the 3 orthogonal planes
                best_t = 1e9
                best_val = np.nan
                if abs(fx) > 1e-6:
                    tx = (sx_n - ox) / fx
                    if tmin <= tx <= tmax and tx < best_t:
                        py_h = oy + tx * fy
                        pz_h = oz + tx * fz
                        if -0.5 <= py_h <= 0.5 and -0.5 <= pz_h <= 0.5:
                            best_t = tx
                            best_val = _trilinear(
                                vol_zyx,
                                (pz_h + 0.5) * (nz - 1),
                                (py_h + 0.5) * (ny - 1),
                                slice_ix,
                            )
                if abs(fy) > 1e-6:
                    ty = (sy_n - oy) / fy
                    if tmin <= ty <= tmax and ty < best_t:
                        px_h = ox + ty * fx
                        pz_h = oz + ty * fz
                        if -0.5 <= px_h <= 0.5 and -0.5 <= pz_h <= 0.5:
                            best_t = ty
                            best_val = _trilinear(
                                vol_zyx,
                                (pz_h + 0.5) * (nz - 1),
                                slice_iy,
                                (px_h + 0.5) * (nx - 1),
                            )
                if abs(fz) > 1e-6:
                    tz = (sz_n - oz) / fz
                    if tmin <= tz <= tmax and tz < best_t:
                        px_h = ox + tz * fx
                        py_h = oy + tz * fy
                        if -0.5 <= px_h <= 0.5 and -0.5 <= py_h <= 0.5:
                            best_t = tz
                            best_val = _trilinear(
                                vol_zyx,
                                slice_iz,
                                (py_h + 0.5) * (ny - 1),
                                (px_h + 0.5) * (nx - 1),
                            )
                # Subtle fallback outline if missed all planes slightly
                out[py, px] = best_val if best_t < 1e8 else np.nan
                continue

            dt = (tmax - tmin) / n_steps
            if mode == 0:
                # MIP (signed: pick value with largest magnitude)
                if signed:
                    best_abs = -1.0
                    best_v = 0.0
                    for s in range(n_steps):
                        t = tmin + (s + 0.5) * dt
                        px_s = ox + t * fx
                        py_s = oy + t * fy
                        pz_s = oz + t * fz
                        val = _trilinear(
                            vol_zyx,
                            (pz_s + 0.5) * (nz - 1),
                            (py_s + 0.5) * (ny - 1),
                            (px_s + 0.5) * (nx - 1),
                        )
                        av = abs(val)
                        if av > best_abs:
                            best_abs = av
                            best_v = val
                    out[py, px] = best_v
                else:
                    best_v = vmin
                    for s in range(n_steps):
                        t = tmin + (s + 0.5) * dt
                        px_s = ox + t * fx
                        py_s = oy + t * fy
                        pz_s = oz + t * fz
                        val = _trilinear(
                            vol_zyx,
                            (pz_s + 0.5) * (nz - 1),
                            (py_s + 0.5) * (ny - 1),
                            (px_s + 0.5) * (nx - 1),
                        )
                        if val > best_v:
                            best_v = val
                    out[py, px] = best_v
            else:
                # Soft alpha front-to-back compositing
                acc_val = 0.0
                acc_a = 0.0
                for s in range(n_steps):
                    t = tmin + (s + 0.5) * dt
                    px_s = ox + t * fx
                    py_s = oy + t * fy
                    pz_s = oz + t * fz
                    val = _trilinear(
                        vol_zyx,
                        (pz_s + 0.5) * (nz - 1),
                        (py_s + 0.5) * (ny - 1),
                        (px_s + 0.5) * (nx - 1),
                    )
                    if signed:
                        alpha = min(1.0, abs(val) / abs_max) * 0.25
                    else:
                        norm = (val - vmin) * inv_span
                        if norm < 0.0:
                            norm = 0.0
                        elif norm > 1.0:
                            norm = 1.0
                        alpha = (norm ** 1.8) * 0.14
                    w = (1.0 - acc_a) * alpha
                    acc_val += w * val
                    acc_a += w
                    if acc_a > 0.96:
                        break
                out[py, px] = (acc_val / max(acc_a, 1e-4)) if acc_a > 0.02 else vmin
    _ = t_slab
    return out


def project_3d_point(
    pt: tuple[float, float, float],
    azim_rad: float,
    elev_rad: float,
    zoom: float,
    out_size: int = 240,
) -> tuple[float, float]:
    """Project a normalized 3D point in [-0.5, 0.5]^3 onto pixel coordinates of render_volume_3d."""
    rx, ry, rz, ux, uy, uz, _, _, _ = _basis_vectors(azim_rad, elev_rad)
    scale = 1.65 / max(zoom, 0.2)
    u = pt[0] * rx + pt[1] * ry + pt[2] * rz
    v = pt[0] * ux + pt[1] * uy + pt[2] * uz
    px = (u / scale + 0.5) * out_size
    py = (0.5 - v / scale) * out_size
    return px, py


class Volume3DWidget(pg.PlotWidget):
    """Interactive mouse-orbit 3D volume viewer built on pyqtgraph + Numba raymarching."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent=parent)
        self.setAspectLocked(True)
        self.hideAxis("bottom")
        self.hideAxis("left")
        self.setMouseEnabled(x=False, y=False)
        self.getPlotItem().setMenuEnabled(False)

        self._img = pg.ImageItem()
        self.addItem(self._img)

        # Bounding-box wireframe edges
        self._wire = pg.PlotCurveItem(pen=pg.mkPen((120, 155, 190, 120), width=1.0), connect="pairs")
        self.addItem(self._wire)

        # X (red), Y (green), Z (cyan) orientation axes
        self._axis_x = pg.PlotCurveItem(pen=pg.mkPen("#ff6b6b", width=2.0))
        self._axis_y = pg.PlotCurveItem(pen=pg.mkPen("#5ad28b", width=2.0))
        self._axis_z = pg.PlotCurveItem(pen=pg.mkPen("#56d9c3", width=2.0))
        for item in (self._axis_x, self._axis_y, self._axis_z):
            self.addItem(item)

        self._vol: np.ndarray | None = None
        self._lut: np.ndarray | None = None
        self._signed = False
        self._vmin = 0.0
        self._vmax = 1.0
        self._mode = 0  # 0=MIP, 1=Alpha, 2=Ortho-Slices
        self._slice_idx = (0, 0, 0)  # (iz, iy, ix)
        self._out_size = 220

        self._azim_deg = 38.0
        self._elev_deg = 24.0
        self._zoom = 1.0
        self._last_pos = None

    def set_volume(
        self,
        vol_zyx: np.ndarray,
        *,
        lut: np.ndarray,
        signed: bool,
        levels: tuple[float, float],
        mode: int = 0,
        slice_idx: tuple[int, int, int] | None = None,
    ) -> None:
        self._vol = np.ascontiguousarray(vol_zyx, dtype=np.float32)
        self._lut = lut
        self._signed = signed
        self._vmin, self._vmax = float(levels[0]), float(levels[1])
        self._mode = mode
        if slice_idx is not None:
            self._slice_idx = slice_idx
        self.render_frame()

    def set_slice_idx(self, iz: int, iy: int, ix: int) -> None:
        self._slice_idx = (iz, iy, ix)
        if self._mode == 2 and self._vol is not None:
            self.render_frame()

    def set_mode(self, mode: int) -> None:
        self._mode = mode
        if self._vol is not None:
            self.render_frame()

    def reset_camera(self) -> None:
        self._azim_deg = 38.0
        self._elev_deg = 24.0
        self._zoom = 1.0
        self.render_frame()

    def render_frame(self) -> None:
        if self._vol is None:
            return
        az = math.radians(self._azim_deg)
        el = math.radians(self._elev_deg)
        iz, iy, ix = self._slice_idx
        nz, ny, nx = self._vol.shape
        iz = max(0, min(iz, nz - 1))
        iy = max(0, min(iy, ny - 1))
        ix = max(0, min(ix, nx - 1))

        # When N_y is 1 (single B-scan), tile slightly for visible 3D slab thickness
        vol = self._vol
        if ny == 1:
            vol = np.repeat(vol, 4, axis=1)
            iy = 2

        img = render_volume_3d(
            vol, az, el, self._zoom, self._mode, self._signed,
            self._vmin, self._vmax, ix, iy, iz, self._out_size,
        )
        # Replace NaNs with vmin (or 0 for signed) so LUT renders background cleanly
        fill = 0.0 if self._signed else self._vmin
        img = np.where(np.isfinite(img), img, np.float32(fill))
        self._img.setImage(img, autoLevels=False, levels=(self._vmin, self._vmax))
        if self._lut is not None:
            self._img.setLookupTable(self._lut)
        self._img.setRect(0.0, 0.0, self._out_size, self._out_size)
        self.setRange(xRange=(0.0, self._out_size), yRange=(0.0, self._out_size), padding=0.04)
        self._update_wireframe(az, el)

    def _update_wireframe(self, az: float, el: float) -> None:
        corners = [
            (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
            (-0.5, -0.5, 0.5),  (0.5, -0.5, 0.5),  (0.5, 0.5, 0.5),  (-0.5, 0.5, 0.5),
        ]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        pts = [project_3d_point(c, az, el, self._zoom, self._out_size) for c in corners]
        xs, ys = [], []
        for a, b in edges:
            xs.extend([pts[a][0], pts[b][0]])
            ys.extend([pts[a][1], pts[b][1]])
        self._wire.setData(xs, ys)

        origin = project_3d_point((-0.5, -0.5, -0.5), az, el, self._zoom, self._out_size)
        for curve, target in (
            (self._axis_x, (-0.18, -0.5, -0.5)),
            (self._axis_y, (-0.5, -0.18, -0.5)),
            (self._axis_z, (-0.5, -0.5, -0.18)),
        ):
            ep = project_3d_point(target, az, el, self._zoom, self._out_size)
            curve.setData([origin[0], ep[0]], [origin[1], ep[1]])

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self._last_pos = ev.position()
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev) -> None:
        if self._last_pos is not None:
            pos = ev.position()
            dx = pos.x() - self._last_pos.x()
            dy = pos.y() - self._last_pos.y()
            self._azim_deg += dx * 0.45
            self._elev_deg = max(-85.0, min(85.0, self._elev_deg + dy * 0.45))
            self._last_pos = pos
            self.render_frame()
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self._last_pos = None
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def wheelEvent(self, ev) -> None:
        delta = ev.angleDelta().y()
        factor = 1.12 if delta > 0 else (1.0 / 1.12)
        self._zoom = max(0.5, min(3.5, self._zoom * factor))
        self.render_frame()
        ev.accept()

    def mouseDoubleClickEvent(self, ev) -> None:
        self.reset_camera()
        ev.accept()
