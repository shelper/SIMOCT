"""Lab beam coordinates and straight optical paths through tilted local voxels."""

import math

import numpy as np
from numba import njit

from octsim.engines.transport import trace_leg


@njit(cache=True)
def box_interval(point, direction, nx, ny, nz, dx, dy, dz, xmin, ymin):
    """Signed entry and exit parameters of a line through the volume."""
    lo, hi = -math.inf, math.inf
    lower = (xmin, ymin, 0.0)
    upper = (xmin + nx * dx, ymin + ny * dy, nz * dz)
    for i in range(3):
        if abs(direction[i]) < 1e-14:
            if point[i] < lower[i] or point[i] >= upper[i]:
                return 1.0, -1.0
        else:
            u = (lower[i] - point[i]) / direction[i]
            v = (upper[i] - point[i]) / direction[i]
            lo, hi = max(lo, min(u, v)), min(hi, max(u, v))
    return lo, hi


@njit(cache=True)
def ray_profile(origin, axis, labels, n_med, dn, dz, dy, dx, xmin, ymin):
    """One central ray for interface returns and truth. Columns give
    [signed lab depth, chord length, one-way OPL at entry, index, label, iz, iy, ix].
    """
    nz, ny, nx = labels.shape
    start, stop = box_interval(origin, axis, nx, ny, nz, dx, dy, dz, xmin, ymin)
    data = np.empty((nx + ny + nz + 2, 8))
    count = 0
    if start >= stop:
        return data[:0]
    bounds = [start, stop]
    for i, (pitch, lower, size) in enumerate(((dx, xmin, nx), (dy, ymin, ny), (dz, 0.0, nz))):
        if abs(axis[i]) > 1e-14:
            for face in range(1, size):
                t = (lower + face * pitch - origin[i]) / axis[i]
                if start < t < stop:
                    bounds.append(t)
    bounds.sort()
    opl = start * n_med[0]
    for j in range(1, len(bounds)):
        left, right = bounds[j - 1], bounds[j]
        if right - left < 1e-12:
            continue
        mid = (left + right) / 2
        ix = min(nx - 1, max(0, int((origin[0] + mid * axis[0] - xmin) / dx)))
        iy = min(ny - 1, max(0, int((origin[1] + mid * axis[1] - ymin) / dy)))
        iz = min(nz - 1, max(0, int((origin[2] + mid * axis[2]) / dz)))
        label = labels[iz, iy, ix]
        index = n_med[label] + dn[iz, iy, ix]
        data[count, 0] = left
        data[count, 1] = right - left
        data[count, 2] = opl
        data[count, 3] = index
        data[count, 4] = label
        data[count, 5] = iz
        data[count, 6] = iy
        data[count, 7] = ix
        count += 1
        opl += (right - left) * index
    return data[:count]


@njit(cache=True)
def point_path(x, y, z, axis, depth, labels, n_med, dn, mu_a, mu_s, dz, dy, dx, xmin, ymin):
    """Trace back from the particle and refer the OPL to the fixed lab plane."""
    nz, ny, nx = labels.shape
    bound = nx * dx + ny * dy + nz * dz
    _, path, attenuation, _ = trace_leg(
        x,
        y,
        z,
        -axis[0],
        -axis[1],
        -axis[2],
        bound,
        math.inf,
        labels,
        n_med,
        dn,
        mu_a,
        mu_s,
        dz,
        dy,
        dx,
        xmin,
        ymin,
    )
    return path + (depth - bound) * n_med[0], attenuation


@njit(cache=True)
def motion_opl(index, ux, uy, uz, vx, vy, vz, displacement):
    """First variation of path length for exp(-i k OPL), in local coordinates."""
    return index * ((ux - vx) * displacement[0] + (uy - vy) * displacement[1] + (uz - vz) * displacement[2])
