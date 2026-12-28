"""Straight-ray segments in a piecewise constant optical medium (lengths in µm)."""

import math

import numpy as np
from numba import njit

from octsim.optics.mie import tt_pdf_sr

ESCAPED = -1
TRUNCATED = -2


@njit(cache=True)
def trace_leg(
    x,
    y,
    z,
    ux,
    uy,
    uz,
    distance,
    scatter_tau,
    labels,
    n_med,
    dn,
    mu_a,
    mu_s,
    dz,
    dy,
    dx,
    x_min,
    y_min,
    crossing_limit=0,
):
    """Return distance, OPL, field attenuation and collision label (or status).

    Launch with a finite scattering optical depth, or pass infinity for
    a ballistic connection to the detector. In the former case sampling
    already accounts for scattering extinction. Both paths absorb.
    """
    nz, ny, nx = labels.shape
    ix = int(math.floor((x - x_min) / dx))
    iy = int(math.floor((y - y_min) / dy))
    iz = int(math.floor(z / dz))
    sx = 1 if ux > 0.0 else -1
    sy = 1 if uy > 0.0 else -1
    sz = 1 if uz > 0.0 else -1
    # Face distances are relative to the launch position. No epsilon-sized
    # gaps, even when several faces coincide or the ray starts on a face.
    tx = (x_min + (ix + (sx > 0)) * dx - x) / ux if ux else math.inf
    ty = (y_min + (iy + (sy > 0)) * dy - y) / uy if uy else math.inf
    tz = ((iz + (sz > 0)) * dz - z) / uz if uz else math.inf
    dtx = dx / abs(ux) if ux else math.inf
    dty = dy / abs(uy) if uy else math.inf
    dtz = dz / abs(uz) if uz else math.inf
    ballistic = math.isinf(scatter_tau)
    traveled = opl = extinction = 0.0
    # A straight leg is monotone in each index. Restart this bound at each
    # scattering event. A tighter diagnostic guard is useful in tests.
    limit = nx + ny + nz + 1
    if crossing_limit > 0:
        limit = min(limit, crossing_limit)
    for _ in range(limit):
        if not (0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz):
            if ballistic:
                opl += (distance - traveled) * n_med[0]
                traveled = distance
            return traveled, opl, math.exp(-0.5 * extinction), ESCAPED

        label = int(labels[iz, iy, ix])
        index = n_med[label] + dn[iz, iy, ix]
        scatter = mu_s[label]
        end = max(traveled, min(tx, ty, tz, distance))
        step = end - traveled
        if not ballistic and scatter_tau < step * scatter:
            step = scatter_tau / scatter
            extinction += step * mu_a[label]
            return traveled + step, opl + step * index, math.exp(-0.5 * extinction), label

        opl += step * index
        extinction += step * (mu_a[label] + (scatter if ballistic else 0.0))
        scatter_tau = max(0.0, scatter_tau - step * scatter)
        traveled = end
        if traveled >= distance:
            return traveled, opl, math.exp(-0.5 * extinction), ESCAPED
        if tx <= end:
            ix += sx
            tx += dtx
        if ty <= end:
            iy += sy
            ty += dty
        if tz <= end:
            iz += sz
            tz += dtz

    # Never score a partial segment as a completed path.
    return traveled, math.nan, math.nan, TRUNCATED


# Gauss quadrature with extra resolution at the ends of the angular
# interval, where the azimuthal fraction of a ring changes rapidly.
_nodes, _weights = np.polynomial.legendre.leggauss(32)
_ANGLES = np.sin(np.pi / 2 * _nodes)
_WEIGHTS = _weights * (np.pi / 2) * np.cos(np.pi / 2 * _nodes)


@njit(cache=True)
def collection_probability(cos_scatter, cos_accept, tt):
    """Integrate a per-steradian phase function over the collection cone.

    A ring at polar angle theta relative to the incoming ray intersects
    the acceptance cone over an azimuth of 2*acos(q). Rings wholly inside
    the cone contribute 2*pi. This also handles sharp forward lobes.
    """
    c = min(1.0, max(-1.0, cos_scatter))
    center = math.acos(c)
    half_angle = math.acos(cos_accept)
    s = math.sqrt(max(0.0, 1.0 - c * c))
    lo = max(0.0, center - half_angle)
    hi = min(math.pi, center + half_angle)
    # Split at the boundary between partial and full rings, if present.
    split = hi
    if center < half_angle:
        split = half_angle - center
    elif center + half_angle > math.pi:
        split = 2 * math.pi - center - half_angle
    result = 0.0
    for left, right in ((lo, split), (split, hi)):
        width = 0.5 * (right - left)
        if width <= 0.0:
            continue
        for i in range(len(_ANGLES)):
            theta = left + width * (1.0 + _ANGLES[i])
            mu = math.cos(theta)
            sin_t = math.sin(theta)
            if s == 0.0:
                arc = 2.0 * math.pi
            else:
                q = (cos_accept - c * mu) / (s * sin_t)
                arc = 2.0 * math.acos(min(1.0, max(-1.0, q)))
            pdf = tt_pdf_sr(mu, tt[0], tt[1], tt[2], tt[3], tt[4])
            result += width * _WEIGHTS[i] * arc * sin_t * pdf
    return min(1.0, result)
