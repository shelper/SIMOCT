"""O(1) CSR voxel-to-particle spatial hash builder for Numba Monte Carlo kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass
class CSRParticleHash:
    """Compressed Sparse Row spatial index mapping linear voxel index -> particle slice."""

    offsets: np.ndarray   # int32 (N_voxels + 1,)
    pos_um: np.ndarray    # float64 (N_particles, 3) reordered by voxel
    vel_um_s: np.ndarray  # float64 (N_particles, 3) reordered by voxel (or empty for static)
    amp: np.ndarray       # float64 (N_particles,) reordered by voxel
    orig_idx: np.ndarray  # int32 (N_particles,) original particle ID (for self-skip)


@njit(cache=True)
def _build_csr_indices(
    pos_um: np.ndarray,
    nz: int,
    ny: int,
    nx: int,
    dz: float,
    dy: float,
    dx: float,
    x_min: float,
    y_min: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Counting-sort particle indices by linear voxel index iz*ny*nx + iy*nx + ix."""
    n_vox = nz * ny * nx
    n_part = pos_um.shape[0]
    counts = np.zeros(n_vox, dtype=np.int32)
    vox_ids = np.full(n_part, -1, dtype=np.int32)

    for i in range(n_part):
        ix = int(math.floor((pos_um[i, 0] - x_min) / dx))
        iy = int(math.floor((pos_um[i, 1] - y_min) / dy))
        iz = int(math.floor(pos_um[i, 2] / dz))
        if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
            v = (iz * ny + iy) * nx + ix
            vox_ids[i] = v
            counts[v] += 1

    offsets = np.zeros(n_vox + 1, dtype=np.int32)
    total = 0
    for v in range(n_vox):
        offsets[v] = total
        total += counts[v]
    offsets[n_vox] = total

    cursor = offsets[:-1].copy()
    order = np.empty(total, dtype=np.int32)
    for i in range(n_part):
        v = vox_ids[i]
        if v >= 0:
            dst = cursor[v]
            order[dst] = i
            cursor[v] = dst + 1
    return offsets, order


def build_csr_hash(
    pos_um: np.ndarray,
    amp: np.ndarray,
    grid_shape: tuple[int, int, int],
    voxel_size_um: tuple[float, float, float],
    x_min_um: float,
    y_min_um: float,
    vel_um_s: np.ndarray | None = None,
) -> CSRParticleHash:
    """Build cache-friendly CSR spatial hash over a 3D voxel grid."""
    nz, ny, nx = grid_shape
    if pos_um.shape[0] == 0:
        return CSRParticleHash(
            offsets=np.zeros(nz * ny * nx + 1, dtype=np.int32),
            pos_um=np.zeros((0, 3), dtype=np.float64),
            vel_um_s=np.zeros((0, 3), dtype=np.float64),
            amp=np.zeros(0, dtype=np.float64),
            orig_idx=np.zeros(0, dtype=np.int32),
        )
    dz, dy, dx = voxel_size_um
    offsets, order = _build_csr_indices(
        np.ascontiguousarray(pos_um, dtype=np.float64),
        nz,
        ny,
        nx,
        float(dz),
        float(dy),
        float(dx),
        float(x_min_um),
        float(y_min_um),
    )
    pos_sorted = np.ascontiguousarray(pos_um[order], dtype=np.float64)
    amp_sorted = np.ascontiguousarray(amp[order], dtype=np.float64)
    if vel_um_s is not None and vel_um_s.shape[0] == pos_um.shape[0]:
        vel_sorted = np.ascontiguousarray(vel_um_s[order], dtype=np.float64)
    else:
        vel_sorted = np.zeros((0, 3), dtype=np.float64)
    return CSRParticleHash(
        offsets=offsets,
        pos_um=pos_sorted,
        vel_um_s=vel_sorted,
        amp=amp_sorted,
        orig_idx=order,
    )
