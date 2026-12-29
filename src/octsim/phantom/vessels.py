"""3D vascular centerline segments, stochastic distributions, Murray's-law trees, and rasterizer."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from octsim.config.schema import (
    ExplicitVesselConfig,
    StochasticVesselsConfig,
    VascularTreeConfig,
)
from octsim.phantom.tissue import BLOOD_LABEL, WALL_LABEL


@dataclass
class VesselSegment:
    """Single cylindrical 3D vessel segment with laminar flow profile."""

    p0_um: np.ndarray        # (3,) [x, y, z] start point in um
    p1_um: np.ndarray        # (3,) [x, y, z] end point in um
    radius_um: float
    wall_um: float
    v_peak_um_s: float       # signed peak velocity along (p1 - p0) in um/s
    profile_power: float = 2.0
    pulsatility_amp: float = 0.0
    heart_rate_hz: float = 1.2
    phase_offset: float = 0.0

    @property
    def axis_vector(self) -> np.ndarray:
        return self.p1_um - self.p0_um

    @property
    def length_um(self) -> float:
        return float(np.linalg.norm(self.p1_um - self.p0_um))

    @property
    def direction(self) -> np.ndarray:
        d = self.p1_um - self.p0_um
        n = float(np.linalg.norm(d))
        if n < 1e-12:
            return np.array([0.0, 1.0, 0.0], dtype=np.float64)
        return d / n


def _unit_dir_from_angles(doppler_deg: float, azimuth_deg: float) -> np.ndarray:
    """Unit vector from polar Doppler angle (from +z beam axis) and azimuth (from +x)."""
    theta = math.radians(doppler_deg)
    phi = math.radians(azimuth_deg)
    sin_t = math.sin(theta)
    return np.array([sin_t * math.cos(phi), sin_t * math.sin(phi), math.cos(theta)], dtype=np.float64)


def _orthonormal_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return two unit vectors orthonormal to unit vector u."""
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, ref)
    e1 /= max(np.linalg.norm(e1), 1e-12)
    e2 = np.cross(u, e1)
    e2 /= max(np.linalg.norm(e2), 1e-12)
    return e1, e2


def segment_distance_3d(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
) -> float:
    """Exact minimum Euclidean distance between 3D line segments [a0, a1] and [b0, b1]."""
    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    eps = 1e-12

    if a <= eps and e <= eps:
        return float(np.linalg.norm(a0 - b0))
    if a <= eps:
        s = 0.0
        t = float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(np.dot(d1, r))
        if e <= eps:
            t = 0.0
            s = float(np.clip(-c / a, 0.0, 1.0))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            if denom > eps:
                s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0))
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = float(np.clip(-c / a, 0.0, 1.0))
            elif t > 1.0:
                t = 1.0
                s = float(np.clip((b - c) / a, 0.0, 1.0))

    c1 = a0 + d1 * s
    c2 = b0 + d2 * t
    return float(np.linalg.norm(c1 - c2))


def segments_collide(
    p0: np.ndarray,
    p1: np.ndarray,
    outer_r: float,
    existing: list[VesselSegment],
    *,
    ignore_indices: set[int] | None = None,
    clearance_um: float = 4.0,
) -> bool:
    """Return True if segment [p0, p1] (with outer radius) overlaps any non-ignored segment."""
    ign = ignore_indices or set()
    for idx, seg in enumerate(existing):
        if idx in ign:
            continue
        min_dist = outer_r + seg.radius_um + seg.wall_um + clearance_um
        if segment_distance_3d(p0, p1, seg.p0_um, seg.p1_um) < min_dist:
            return True
    return False


def sample_von_mises_fisher(
    mean_dir: np.ndarray,
    kappa: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample a 3D unit vector from the Von Mises-Fisher distribution (Wood's algorithm)."""
    mu = mean_dir / max(np.linalg.norm(mean_dir), 1e-12)
    if kappa < 1e-6:
        v = rng.standard_normal(3)
        return v / max(np.linalg.norm(v), 1e-12)
    # For d=3, closed-form exact inverse CDF for w = cos(alpha):
    u = float(rng.uniform(1e-12, 1.0))
    w = 1.0 + math.log(u + (1.0 - u) * math.exp(-2.0 * kappa)) / kappa
    w = float(np.clip(w, -1.0, 1.0))
    sin_a = math.sqrt(max(0.0, 1.0 - w * w))
    phi = float(rng.uniform(0.0, 2.0 * math.pi))
    e1, e2 = _orthonormal_basis(mu)
    return w * mu + sin_a * (math.cos(phi) * e1 + math.sin(phi) * e2)


def build_explicit_vessels(configs: list[ExplicitVesselConfig]) -> list[VesselSegment]:
    """Convert explicit vessel configs into 3D VesselSegment objects."""
    segments: list[VesselSegment] = []
    for v in configs:
        c = np.array(v.center_um, dtype=np.float64)
        u = _unit_dir_from_angles(v.doppler_angle_deg, v.azimuth_deg)
        half = 0.5 * v.length_um
        segments.append(
            VesselSegment(
                p0_um=c - half * u,
                p1_um=c + half * u,
                radius_um=v.radius_um,
                wall_um=v.wall_thickness_um,
                v_peak_um_s=v.peak_velocity_mm_s * 1e3,
                profile_power=v.profile_power,
                pulsatility_amp=v.pulsatility_amp,
                heart_rate_hz=v.heart_rate_hz,
            )
        )
    return segments


def _sample_radii(cfg: StochasticVesselsConfig, rng: np.random.Generator) -> np.ndarray:
    n = cfg.n_vessels
    if cfg.radius_dist == "fixed":
        r = np.full(n, cfg.radius_mean_um, dtype=np.float64)
    elif cfg.radius_dist == "uniform":
        r = rng.uniform(cfg.radius_min_um, cfg.radius_max_um, size=n)
    elif cfg.radius_dist == "lognormal":
        cv = cfg.radius_std_um / max(cfg.radius_mean_um, 1e-6)
        sigma2 = math.log(1.0 + cv * cv)
        mu = math.log(max(cfg.radius_mean_um, 1e-6)) - 0.5 * sigma2
        r = rng.lognormal(mu, math.sqrt(sigma2), size=n)
    elif cfg.radius_dist == "gamma":
        if cfg.radius_std_um <= 1e-6:
            r = np.full(n, cfg.radius_mean_um, dtype=np.float64)
        else:
            k = (cfg.radius_mean_um / cfg.radius_std_um) ** 2
            theta = (cfg.radius_std_um**2) / cfg.radius_mean_um
            r = rng.gamma(k, theta, size=n)
    else:
        raise ValueError(f"Unknown radius_dist: {cfg.radius_dist}")
    return np.clip(r, cfg.radius_min_um, cfg.radius_max_um)


def generate_stochastic_vessels(
    cfg: StochasticVesselsConfig,
    box_min_um: tuple[float, float, float],
    box_max_um: tuple[float, float, float],
    rng: np.random.Generator,
    existing_segments: list[VesselSegment] | None = None,
) -> list[VesselSegment]:
    """Generate a random population of non-overlapping 3D vessels with specified distributions."""
    if not cfg.enabled or cfg.n_vessels <= 0:
        return []

    x0, y0, z_box_min = box_min_um
    x1, y1, z_box_max = box_max_um
    pad_x = 0.08 * (x1 - x0)
    z_lo, z_hi = cfg.depth_range_um
    radii = _sample_radii(cfg, rng)

    mean_dir = _unit_dir_from_angles(cfg.mean_doppler_deg, cfg.mean_azimuth_deg)
    seg_len = max(250.0, 0.9 * (y1 - y0))
    half = 0.5 * seg_len
    ref_r = float(np.median(radii))

    all_segs: list[VesselSegment] = list(existing_segments or [])
    segments: list[VesselSegment] = []

    def _sample_orientation() -> np.ndarray:
        if cfg.orientation_dist == "fixed":
            return mean_dir.copy()
        if cfg.orientation_dist == "uniform_range":
            th = float(rng.uniform(*cfg.doppler_angle_range_deg))
            ph = float(rng.uniform(-180.0, 180.0))
            return _unit_dir_from_angles(th, ph)
        if cfg.orientation_dist == "von_mises_fisher":
            return sample_von_mises_fisher(mean_dir, cfg.vmf_kappa, rng)
        if cfg.orientation_dist == "isotropic_3d":
            v = rng.standard_normal(3)
            return v / max(np.linalg.norm(v), 1e-12)
        raise ValueError(f"Unknown orientation_dist: {cfg.orientation_dist}")

    max_attempts = cfg.n_vessels * 150
    attempts = 0
    while len(segments) < cfg.n_vessels and attempts < max_attempts:
        attempts += 1
        r = float(radii[len(segments)])
        outer_r = r * (1.0 + cfg.wall_ratio)
        cx = float(rng.uniform(x0 + pad_x, x1 - pad_x))
        cy = float(rng.uniform(0.35 * y0, 0.35 * y1))
        if cfg.location_dist == "layered_depth":
            cz = float(np.clip(rng.normal(cfg.depth_mean_um, cfg.depth_std_um), z_lo, z_hi))
        else:
            cz = float(rng.uniform(z_lo, z_hi))
        c = np.array([cx, cy, cz], dtype=np.float64)
        u = _sample_orientation()
        p0 = c - half * u
        p1 = c + half * u
        # Clip ends softly inside tissue depth bounds
        z_min_c = min(z_box_min, z_lo)
        z_max_c = max(z_box_max, z_hi)
        p0[2] = float(np.clip(p0[2], z_min_c + outer_r, z_max_c - outer_r))
        p1[2] = float(np.clip(p1[2], z_min_c + outer_r, z_max_c - outer_r))
        if np.linalg.norm(p1 - p0) < 20.0:
            continue

        # Enforce exact 3D non-overlap across ALL location distributions
        if segments_collide(p0, p1, outer_r, all_segs, clearance_um=4.0):
            continue

        if cfg.velocity_dist == "fixed":
            v_mm_s = cfg.velocity_mean_mm_s
        elif cfg.velocity_dist == "uniform":
            lo = max(0.2, cfg.velocity_mean_mm_s - cfg.velocity_std_mm_s)
            hi = cfg.velocity_mean_mm_s + cfg.velocity_std_mm_s
            v_mm_s = float(rng.uniform(lo, hi))
        elif cfg.velocity_dist == "lognormal":
            cv = cfg.velocity_std_mm_s / max(cfg.velocity_mean_mm_s, 1e-6)
            sig2 = math.log(1.0 + cv * cv)
            mu = math.log(max(cfg.velocity_mean_mm_s, 1e-6)) - 0.5 * sig2
            v_mm_s = float(rng.lognormal(mu, math.sqrt(sig2)))
        elif cfg.velocity_dist == "murray_coupled":
            jitter = float(rng.uniform(0.85, 1.15))
            v_mm_s = cfg.velocity_mean_mm_s * (r / max(ref_r, 1.0)) * jitter
        else:
            raise ValueError(f"Unknown velocity_dist: {cfg.velocity_dist}")

        if rng.random() < 0.5:
            v_mm_s = -v_mm_s

        seg = VesselSegment(
            p0_um=p0,
            p1_um=p1,
            radius_um=r,
            wall_um=r * cfg.wall_ratio,
            v_peak_um_s=v_mm_s * 1e3,
            profile_power=cfg.profile_power,
        )
        segments.append(seg)
        all_segs.append(seg)

    return segments


def generate_vascular_tree(
    cfg: VascularTreeConfig,
    box_min_um: tuple[float, float, float],
    box_max_um: tuple[float, float, float],
    rng: np.random.Generator,
    existing_segments: list[VesselSegment] | None = None,
) -> list[VesselSegment]:
    """Generate a non-overlapping procedural 3D Murray's-law branching vascular centerline tree.

    Enforces Murray's law R_parent^m = R_left^m + R_right^m and volumetric flow
    conservation Q_parent = Q_left + Q_right (for Poiseuille: Q = 0.5 * pi * R^2 * v_peak).
    """
    if not cfg.enabled:
        return []

    bmin = np.array(box_min_um, dtype=np.float64)
    bmax = np.array(box_max_um, dtype=np.float64)
    m_exp = cfg.murray_exponent
    all_existing: list[VesselSegment] = list(existing_segments or [])
    segments: list[VesselSegment] = []

    def _clip_point(pt: np.ndarray, radius: float) -> np.ndarray:
        margin = max(radius * 1.5, 25.0)
        return np.array(
            [
                float(np.clip(pt[0], bmin[0] + margin, bmax[0] - margin)),
                float(np.clip(pt[1], bmin[1] + margin, bmax[1] - margin)),
                float(np.clip(pt[2], bmin[2] + margin, bmax[2] - margin)),
            ],
            dtype=np.float64,
        )

    def _grow(
        start: np.ndarray,
        direction: np.ndarray,
        radius: float,
        v_peak_um_s: float,
        length: float,
        depth: int,
        parent_idx: int | None = None,
        sibling_idx: int | None = None,
    ) -> int | None:
        u = direction / max(np.linalg.norm(direction), 1e-12)
        outer_r = radius * (1.0 + cfg.wall_ratio)
        # Keep each sub-segment longer than 2*outer_r so consecutive segments of a thick trunk
        # never falsely collide with each other when tortuosity is enabled.
        n_sub = max(1, min(3, int(length / max(2.2 * outer_r, 40.0)))) if cfg.tortuosity > 0.0 else 1
        sub_len = length / n_sub
        cur = start.copy()
        cur_u = u.copy()
        first_idx: int | None = None
        prev_idx: int | None = parent_idx

        for sub_i in range(n_sub):
            ignore: set[int] = set()
            if sub_i == 0:
                if parent_idx is not None:
                    ignore.add(parent_idx)
                if sibling_idx is not None:
                    ignore.add(sibling_idx)
            elif prev_idx is not None:
                ignore.add(prev_idx)

            chosen_nxt: np.ndarray | None = None
            chosen_u: np.ndarray | None = None
            n_tries = 12 if cfg.tortuosity > 0.0 else 1
            for t_i in range(n_tries):
                if t_i == 0:
                    cand_u = cur_u.copy()
                    if cfg.tortuosity > 0.0:
                        jitter = rng.standard_normal(3) * cfg.tortuosity * 0.45
                        cand_u = cand_u + jitter
                        cand_u /= max(np.linalg.norm(cand_u), 1e-12)
                else:
                    jitter = rng.standard_normal(3) * max(cfg.tortuosity, 0.25) * 0.65
                    cand_u = cur_u + jitter
                    cand_u /= max(np.linalg.norm(cand_u), 1e-12)
                nxt = _clip_point(cur + sub_len * cand_u, radius)
                if np.linalg.norm(nxt - cur) < 5.0:
                    continue
                if not segments_collide(
                    cur, nxt, outer_r, all_existing, ignore_indices=ignore, clearance_um=3.0
                ):
                    chosen_nxt = nxt
                    chosen_u = cand_u
                    break

            if chosen_nxt is None or chosen_u is None:
                break

            seg = VesselSegment(
                p0_um=cur.copy(),
                p1_um=chosen_nxt.copy(),
                radius_um=radius,
                wall_um=radius * cfg.wall_ratio,
                v_peak_um_s=v_peak_um_s,
                profile_power=cfg.profile_power,
            )
            seg_idx = len(all_existing)
            all_existing.append(seg)
            segments.append(seg)
            if first_idx is None:
                first_idx = seg_idx
            prev_idx = seg_idx
            cur = chosen_nxt
            cur_u = chosen_u

        if first_idx is None or prev_idx is None or depth <= 0 or radius < 5.0:
            return first_idx

        # Asymmetric Murray split ratio alpha in [0.38, 0.62]
        frac_l = float(rng.uniform(0.38, 0.62))
        frac_r = 1.0 - frac_l
        r_l = radius * (frac_l ** (1.0 / m_exp))
        r_r = radius * (frac_r ** (1.0 / m_exp))
        # Exact volumetric flow conservation: Q = c * R^2 * v_peak
        q_parent = (radius**2) * v_peak_um_s
        v_l = (q_parent * frac_l) / max(r_l**2, 1e-9)
        v_r = (q_parent * frac_r) / max(r_r**2, 1e-9)

        len_l = length * float(rng.uniform(0.72, 0.92))
        len_r = length * float(rng.uniform(0.72, 0.92))
        ang_l = math.radians(max(cfg.branch_angle_deg * float(rng.uniform(0.8, 1.25)), 18.0))
        ang_r = math.radians(max(cfg.branch_angle_deg * float(rng.uniform(0.8, 1.25)), 18.0))
        ang_l = min(ang_l, math.radians(75.0))
        ang_r = min(ang_r, math.radians(75.0))

        e1, e2 = _orthonormal_basis(cur_u)
        base_roll = float(rng.uniform(0.0, 2.0 * math.pi))
        chosen_dirs: tuple[np.ndarray, np.ndarray] | None = None
        outer_l = r_l * (1.0 + cfg.wall_ratio)
        outer_r_d = r_r * (1.0 + cfg.wall_ratio)
        n_sub_l = max(1, min(3, int(len_l / max(2.2 * outer_l, 40.0)))) if cfg.tortuosity > 0.0 else 1
        n_sub_r = max(1, min(3, int(len_r / max(2.2 * outer_r_d, 40.0)))) if cfg.tortuosity > 0.0 else 1
        probe_len_l = len_l / n_sub_l
        probe_len_r = len_r / n_sub_r
        ignore_parent = {prev_idx}

        for r_try in range(12):
            roll = base_roll + r_try * (math.pi / 6.0)
            plane_perp = math.cos(roll) * e1 + math.sin(roll) * e2
            dl = math.cos(ang_l) * cur_u + math.sin(ang_l) * plane_perp
            dr = math.cos(ang_r) * cur_u - math.sin(ang_r) * plane_perp
            el = _clip_point(cur + probe_len_l * dl, r_l)
            er = _clip_point(cur + probe_len_r * dr, r_r)
            if np.linalg.norm(el - cur) < 5.0 or np.linalg.norm(er - cur) < 5.0:
                continue
            if np.linalg.norm(el - er) < 10.0:
                continue
            if segments_collide(cur, el, outer_l, all_existing, ignore_indices=ignore_parent, clearance_um=3.0):
                continue
            if segments_collide(cur, er, outer_r_d, all_existing, ignore_indices=ignore_parent, clearance_um=3.0):
                continue
            chosen_dirs = (dl, dr)
            break

        if chosen_dirs is None:
            return first_idx

        dl, dr = chosen_dirs
        l_first = _grow(cur, dl, r_l, v_l, len_l, depth - 1, parent_idx=prev_idx, sibling_idx=None)
        _grow(cur, dr, r_r, v_r, len_r, depth - 1, parent_idx=prev_idx, sibling_idx=l_first)
        return first_idx

    root_pos = np.array(cfg.root_pos_um, dtype=np.float64)
    root_dir = np.array(cfg.root_dir, dtype=np.float64)
    _grow(
        start=root_pos,
        direction=root_dir,
        radius=cfg.root_radius_um,
        v_peak_um_s=cfg.root_velocity_mm_s * 1e3,
        length=cfg.branch_length_um,
        depth=cfg.max_depth,
    )
    return segments


@njit(cache=True)
def _rasterize_segments_jit(
    p0: np.ndarray,
    p1: np.ndarray,
    radii: np.ndarray,
    walls: np.ndarray,
    v_peaks: np.ndarray,
    powers: np.ndarray,
    labels: np.ndarray,
    velocity: np.ndarray,
    segment_ids: np.ndarray,
    dz: float,
    dy: float,
    dx: float,
    x_min: float,
    y_min: float,
    wall_label: int,
    blood_label: int,
) -> None:
    """Fast bounding-box rasterizer for 3D vessel segments into labels + velocity field."""
    nz, ny, nx = labels.shape
    n_seg = p0.shape[0]

    # Pass 1: walls (so overlapping lumens always overwrite walls)
    for s in range(n_seg):
        outer = radii[s] + walls[s]
        if walls[s] <= 0.0:
            continue
        ax0, ay0, az0 = p0[s, 0], p0[s, 1], p0[s, 2]
        ax1, ay1, az1 = p1[s, 0], p1[s, 1], p1[s, 2]
        ux = ax1 - ax0
        uy = ay1 - ay0
        uz = az1 - az0
        len2 = ux * ux + uy * uy + uz * uz
        if len2 < 1e-12:
            continue

        ix0 = max(0, int(math.floor((min(ax0, ax1) - outer - x_min) / dx)))
        ix1 = min(nx - 1, int(math.ceil((max(ax0, ax1) + outer - x_min) / dx)))
        iy0 = max(0, int(math.floor((min(ay0, ay1) - outer - y_min) / dy)))
        iy1 = min(ny - 1, int(math.ceil((max(ay0, ay1) + outer - y_min) / dy)))
        iz0 = max(0, int(math.floor((min(az0, az1) - outer) / dz)))
        iz1 = min(nz - 1, int(math.ceil((max(az0, az1) + outer) / dz)))

        for iz in range(iz0, iz1 + 1):
            pz = (iz + 0.5) * dz
            for iy in range(iy0, iy1 + 1):
                py = y_min + (iy + 0.5) * dy
                for ix in range(ix0, ix1 + 1):
                    px = x_min + (ix + 0.5) * dx
                    t = ((px - ax0) * ux + (py - ay0) * uy + (pz - az0) * uz) / len2
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                    rx = px - (ax0 + t * ux)
                    ry = py - (ay0 + t * uy)
                    rz = pz - (az0 + t * uz)
                    if rx * rx + ry * ry + rz * rz <= outer * outer and labels[iz, iy, ix] != blood_label:
                        labels[iz, iy, ix] = wall_label

    # Pass 2: blood lumen and exact 3D laminar velocity vector
    for s in range(n_seg):
        r = radii[s]
        ax0, ay0, az0 = p0[s, 0], p0[s, 1], p0[s, 2]
        ax1, ay1, az1 = p1[s, 0], p1[s, 1], p1[s, 2]
        ux = ax1 - ax0
        uy = ay1 - ay0
        uz = az1 - az0
        len2 = ux * ux + uy * uy + uz * uz
        if len2 < 1e-12:
            continue
        inv_len = 1.0 / math.sqrt(len2)
        dx_u = ux * inv_len
        dy_u = uy * inv_len
        dz_u = uz * inv_len
        vp = v_peaks[s]
        pw = powers[s]

        ix0 = max(0, int(math.floor((min(ax0, ax1) - r - x_min) / dx)))
        ix1 = min(nx - 1, int(math.ceil((max(ax0, ax1) + r - x_min) / dx)))
        iy0 = max(0, int(math.floor((min(ay0, ay1) - r - y_min) / dy)))
        iy1 = min(ny - 1, int(math.ceil((max(ay0, ay1) + r - y_min) / dy)))
        iz0 = max(0, int(math.floor((min(az0, az1) - r) / dz)))
        iz1 = min(nz - 1, int(math.ceil((max(az0, az1) + r) / dz)))

        for iz in range(iz0, iz1 + 1):
            pz = (iz + 0.5) * dz
            for iy in range(iy0, iy1 + 1):
                py = y_min + (iy + 0.5) * dy
                for ix in range(ix0, ix1 + 1):
                    px = x_min + (ix + 0.5) * dx
                    t = ((px - ax0) * ux + (py - ay0) * uy + (pz - az0) * uz) / len2
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                    rx = px - (ax0 + t * ux)
                    ry = py - (ay0 + t * uy)
                    rz = pz - (az0 + t * uz)
                    d2 = rx * rx + ry * ry + rz * rz
                    if d2 <= r * r:
                        rn = math.sqrt(d2) / r
                        speed = vp * (1.0 - (rn ** pw))
                        labels[iz, iy, ix] = blood_label
                        if segment_ids.size:
                            segment_ids[iz, iy, ix] = s
                        velocity[0, iz, iy, ix] = speed * dx_u
                        velocity[1, iz, iy, ix] = speed * dy_u
                        velocity[2, iz, iy, ix] = speed * dz_u


def rasterize_segments_to_volume(
    segments: list[VesselSegment],
    labels: np.ndarray,
    velocity_um_s: np.ndarray,
    voxel_size_um: tuple[float, float, float],
    x_min_um: float,
    y_min_um: float,
    segment_ids: np.ndarray | None = None,
) -> None:
    """In-place rasterization of vessel segments into labeled volume and velocity field."""
    if not segments:
        return
    p0 = np.ascontiguousarray([s.p0_um for s in segments], dtype=np.float64)
    p1 = np.ascontiguousarray([s.p1_um for s in segments], dtype=np.float64)
    radii = np.ascontiguousarray([s.radius_um for s in segments], dtype=np.float64)
    walls = np.ascontiguousarray([s.wall_um for s in segments], dtype=np.float64)
    v_peaks = np.ascontiguousarray([s.v_peak_um_s for s in segments], dtype=np.float64)
    powers = np.ascontiguousarray([s.profile_power for s in segments], dtype=np.float64)
    dz, dy, dx = voxel_size_um
    _rasterize_segments_jit(
        p0,
        p1,
        radii,
        walls,
        v_peaks,
        powers,
        labels,
        velocity_um_s,
        segment_ids if segment_ids is not None else np.empty((0, 0, 0), dtype=np.int32),
        float(dz),
        float(dy),
        float(dx),
        float(x_min_um),
        float(y_min_um),
        WALL_LABEL,
        BLOOD_LABEL,
    )
