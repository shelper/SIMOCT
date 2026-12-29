"""Chronological particle histories in local coordinates, shared across optics and wavelengths."""

import math

import numpy as np
from numba import njit
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from octsim.phantom.tissue import BLOOD_LABEL


class VolumeFlow:
    """Midpoint advection in a labeled lumen with closed walls and flux-weighted reinjection."""

    def __init__(self, ph, rng):
        self.blood = ph.labels == BLOOD_LABEL
        self.rng = rng
        self.origin = np.array([ph.x_min_um, ph.y_min_um, 0.0])
        self.pitch = np.array(ph.voxel_size_um[::-1])
        self.velocity = ph.velocity_um_s
        self.limit = 0.25 * min(self.pitch) / max(1e-12, np.linalg.norm(self.velocity, axis=0).max())
        self.outlet = ph.outlet
        self.replaced = 0
        self.closed = ph.inlet is None
        if not self.closed:
            cells = np.argwhere(ph.inlet)
            flow = self.velocity[:, ph.inlet].T
            # Only inward flow through exposed inlet faces contributes.
            # Divide the flux by voxel volume, common to all cells.
            rates = np.zeros(len(cells))
            for axis in range(3):
                for sign in (-1, 1):
                    upstream = cells.copy()
                    upstream[:, 2 - axis] -= sign
                    inside = np.all((upstream >= 0) & (upstream < self.blood.shape), axis=1)
                    inside[inside] = self.blood[tuple(upstream[inside].T)]
                    rates += ~inside * np.maximum(0.0, sign * flow[:, axis]) / self.pitch[axis]
            if rates.sum() <= 0:
                raise ValueError("Inlet has no flux")
            self.inlets = cells[:, ::-1]
            self.weights = rates / rates.sum()

    def _index(self, points):
        return np.floor((points - self.origin) / self.pitch).astype(int)[:, ::-1]

    def contains(self, points):
        idx = self._index(points)
        good = np.all((idx >= 0) & (idx < self.blood.shape), axis=1)
        good[good] = self.blood[tuple(idx[good].T)]
        return good

    def sample(self, points):
        coords = ((points - self.origin) / self.pitch - 0.5)[:, ::-1].T
        return np.column_stack([map_coordinates(v, coords, order=1, mode="nearest") for v in self.velocity])

    def advance(self, pos, dt, diffusion):
        n = max(1, math.ceil(dt / self.limit), math.ceil(2 * diffusion * dt / (0.2 * min(self.pitch)) ** 2))
        h = dt / n
        displacement = np.zeros_like(pos)
        for _ in range(n):
            mid = pos + (0.5 * h) * self.sample(pos)
            step = h * self.sample(mid)
            if diffusion:
                step += self.rng.normal(0, math.sqrt(2 * diffusion * h), pos.shape)
            candidate = pos + step
            valid = self.contains(candidate) & self.contains(mid)
            # Retain the tangential component at a stair-stepped wall.
            if not valid.all():
                sliding = pos[~valid].copy()
                for axis in range(3):
                    trial = sliding.copy()
                    trial[:, axis] += step[~valid, axis]
                    ok = self.contains(trial)
                    sliding[ok] = trial[ok]
                candidate[~valid] = sliding
            displacement += candidate - pos
            if not self.closed:
                leaving = self.outlet[tuple(self._index(candidate).T)]
                count = int(leaving.sum())
                if count:
                    chosen = self.rng.choice(len(self.weights), count, p=self.weights)
                    candidate[leaving] = self.origin + (self.inlets[chosen] + self.rng.random((count, 3))) * self.pitch
                    self.replaced += count
            pos = candidate
        return pos, displacement


@njit(cache=True)
def _segment_positions(t, initial, indices, speed, s0, length, directions, amplitude, heart_rate, offset, pos, displ):
    for j in range(len(initial)):
        seg = indices[j]
        omega = 2 * math.pi * heart_rate[seg]
        effective = t
        if omega > 0 and amplitude[seg] > 0:
            effective += amplitude[seg] * (1.0 - math.cos(omega * t)) / omega
        travel = speed[j] * effective
        wrapped = (s0[j] + travel) % length[seg] - s0[j]
        for axis in range(3):
            direction = directions[seg, axis]
            pos[j, axis] = initial[j, axis] + wrapped * direction + offset[j, axis]
            # Crossing a periodic seam is not a physical backward displacement.
            displ[j, axis] = travel * direction + offset[j, axis]


class ParticleHistory:
    def __init__(self, ph, cfg):
        self.cloud = c = ph.scatterers
        self.max_displacement_um = 0.0
        self.last = 0.0
        self.pos = c.dyn_pos0_um.copy()
        self.offset = np.zeros_like(self.pos)
        self.diffusion = cfg.flow.diffusion_um2_s
        self.rng = np.random.default_rng(cfg.engine.seed + 7717)
        self.volume = VolumeFlow(ph, self.rng) if len(self.pos) and not ph.segments else None
        self.ids = np.empty((0, 0, 0), dtype=np.int32)
        if cfg.engine.dynamic_ms and cfg.engine.max_scattering_order > 1 and cfg.engine.ms_field_gain and len(self.pos):
            # Fixed associations keep collision identities stable across repeat scans.
            self.ids = np.full(ph.shape, -1, dtype=np.int32)
            voxels = np.argwhere(ph.labels == BLOOD_LABEL)
            centers = (voxels[:, ::-1] + 0.5) * ph.voxel_size_um[::-1] + [ph.x_min_um, ph.y_min_um, 0.0]
            self.ids[tuple(voxels.T)] = cKDTree(self.pos).query(centers)[1]

    def sample(self, times):
        c = self.cloud
        positions = np.empty((len(times), *self.pos.shape))
        displacements = np.empty_like(positions)
        if not len(self.pos):
            return positions, displacements
        for i, t in enumerate(times):
            dt = t - self.last
            if dt < -1e-14:
                raise ValueError("Particle histories require chronological acquisition")
            if self.volume:
                if dt > 0:
                    self.pos, increment = self.volume.advance(self.pos, dt, self.diffusion)
                    self.offset += increment
                positions[i], displacements[i] = self.pos, self.offset
            else:
                if self.diffusion and dt > 0:
                    self.offset += self.rng.normal(0.0, math.sqrt(2 * self.diffusion * dt), self.pos.shape)
                _segment_positions(
                    t,
                    self.pos,
                    c.dyn_seg_idx,
                    c.dyn_speed_um_s,
                    c.dyn_s0_um,
                    c.seg_len_um,
                    c.seg_dir,
                    c.seg_pulsatility,
                    c.seg_hr_hz,
                    self.offset,
                    positions[i],
                    displacements[i],
                )
            if self.ids.size:
                squared = np.einsum("ij,ij->i", displacements[i], displacements[i])
                self.max_displacement_um = max(self.max_displacement_um, math.sqrt(squared.max()))
            self.last = t
        return positions, displacements
