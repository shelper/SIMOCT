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
) -> list[VesselSegment]:
    """Generate a random population of 3D vessels with specified distributions."""
    if not cfg.enabled or cfg.n_vessels <= 0:
        return []

    x0, y0, _ = box_min_um
    x1, y1, _ = box_max_um
    pad_x = 0.08 * (x1 - x0)
    z_lo, z_hi = cfg.depth_range_um
    radii = _sample_radii(cfg, rng)

    centers: list[np.ndarray] = []
    max_attempts = cfg.n_vessels * 60
    attempts = 0
    while len(centers) < cfg.n_vessels and attempts < max_attempts:
        attempts += 1
        cx = float(rng.uniform(x0 + pad_x, x1 - pad_x))
        cy = float(rng.uniform(0.35 * y0, 0.35 * y1))
        if cfg.location_dist == "layered_depth":
            cz = float(np.clip(rng.normal(cfg.depth_mean_um, cfg.depth_std_um), z_lo, z_hi))
        else:
            cz = float(rng.uniform(z_lo, z_hi))
        cand = np.array([cx, cy, cz], dtype=np.float64)

        if cfg.location_dist == "poisson_disk" and centers:
            r_new = radii[len(centers)]
            ok = True
            for i_prev, prev in enumerate(centers):
                dist_xz = math.hypot(cand[0] - prev[0], cand[2] - prev[2])
                min_sep = 1.25 * (r_new + radii[i_prev]) * (1.0 + cfg.wall_ratio)
                if dist_xz < min_sep:
                    ok = False
                    break
            if not ok:
                continue
        centers.append(cand)

    mean_dir = _unit_dir_from_angles(cfg.mean_doppler_deg, cfg.mean_azimuth_deg)
    seg_len = max(250.0, 0.9 * (y1 - y0))
    ref_r = float(np.median(radii))
    segments: list[VesselSegment] = []

    for i, c in enumerate(centers):
        r = float(radii[i])
        if cfg.orientation_dist == "fixed":
            u = mean_dir.copy()
        elif cfg.orientation_dist == "uniform_range":
            th = float(rng.uniform(*cfg.doppler_angle_range_deg))
            ph = float(rng.uniform(-180.0, 180.0))
            u = _unit_dir_from_angles(th, ph)
        elif cfg.orientation_dist == "von_mises_fisher":
            u = sample_von_mises_fisher(mean_dir, cfg.vmf_kappa, rng)
        elif cfg.orientation_dist == "isotropic_3d":
            v = rng.standard_normal(3)
            u = v / max(np.linalg.norm(v), 1e-12)
        else:
            raise ValueError(f"Unknown orientation_dist: {cfg.orientation_dist}")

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
            # For Murray's law Q ~ R^3 and Q ~ v * R^2 => v ~ R
            jitter = float(rng.uniform(0.85, 1.15))
            v_mm_s = cfg.velocity_mean_mm_s * (r / max(ref_r, 1.0)) * jitter
        else:
            raise ValueError(f"Unknown velocity_dist: {cfg.velocity_dist}")

        # Randomly alternate flow direction sign for realistic arteries/veins
        if rng.random() < 0.5:
            v_mm_s = -v_mm_s

        half = 0.5 * seg_len
        segments.append(
            VesselSegment(
                p0_um=c - half * u,
                p1_um=c + half * u,
                radius_um=r,
                wall_um=r * cfg.wall_ratio,
                v_peak_um_s=v_mm_s * 1e3,
                profile_power=cfg.profile_power,
            )
        )
    return segments


def generate_vascular_tree(
    cfg: VascularTreeConfig,
    box_min_um: tuple[float, float, float],
    box_max_um: tuple[float, float, float],
    rng: np.random.Generator,
) -> list[VesselSegment]:
    """Generate a procedural 3D Murray's-law branching vascular centerline tree.

    Enforces Murray's law R_parent^m = R_left^m + R_right^m and volumetric flow
    conservation Q_parent = Q_left + Q_right (for Poiseuille: Q = 0.5 * pi * R^2 * v_peak).
    """
    if not cfg.enabled:
        return []

    bmin = np.array(box_min_um, dtype=np.float64)
    bmax = np.array(box_max_um, dtype=np.float64)
    m_exp = cfg.murray_exponent
    segments: list[VesselSegment] = []

    def _grow(
        start: np.ndarray,
        direction: np.ndarray,
        radius: float,
        v_peak_um_s: float,
        length: float,
        depth: int,
    ) -> None:
        u = direction / max(np.linalg.norm(direction), 1e-12)
        n_sub = 3 if cfg.tortuosity > 0.0 else 1
        sub_len = length / n_sub
        cur = start.copy()
        cur_u = u.copy()

        for _ in range(n_sub):
            if cfg.tortuosity > 0.0:
                jitter = rng.standard_normal(3) * cfg.tortuosity * 0.45
                cur_u = cur_u + jitter
                cur_u /= max(np.linalg.norm(cur_u), 1e-12)
            nxt = cur + sub_len * cur_u
            # Gently steer away from vertical boundaries so tree stays inside tissue
            margin = max(radius * 1.5, 25.0)
            nxt[0] = float(np.clip(nxt[0], bmin[0] + margin, bmax[0] - margin))
            nxt[1] = float(np.clip(nxt[1], bmin[1] + margin, bmax[1] - margin))
            nxt[2] = float(np.clip(nxt[2], bmin[2] + margin, bmax[2] - margin))
            if np.linalg.norm(nxt - cur) < 5.0:
                return
            segments.append(
                VesselSegment(
                    p0_um=cur.copy(),
                    p1_um=nxt.copy(),
                    radius_um=radius,
                    wall_um=radius * cfg.wall_ratio,
                    v_peak_um_s=v_peak_um_s,
                    profile_power=cfg.profile_power,
                )
            )
            cur = nxt

        if depth <= 0 or radius < 5.0:
            return

        # Asymmetric Murray split ratio alpha in [0.38, 0.62]
        frac_l = float(rng.uniform(0.38, 0.62))
        frac_r = 1.0 - frac_l
        r_l = radius * (frac_l ** (1.0 / m_exp))
        r_r = radius * (frac_r ** (1.0 / m_exp))
        # Exact volumetric flow conservation: Q = c * R^2 * v_peak
        q_parent = (radius**2) * v_peak_um_s
        v_l = (q_parent * frac_l) / max(r_l**2, 1e-9)
        v_r = (q_parent * frac_r) / max(r_r**2, 1e-9)

        # Build bifurcation plane with random roll around parent axis
        e1, e2 = _orthonormal_basis(cur_u)
        roll = float(rng.uniform(0.0, 2.0 * math.pi))
        plane_perp = math.cos(roll) * e1 + math.sin(roll) * e2

        ang_l = math.radians(cfg.branch_angle_deg * float(rng.uniform(0.8, 1.25)))
        ang_r = math.radians(cfg.branch_angle_deg * float(rng.uniform(0.8, 1.25)))
        dir_l = math.cos(ang_l) * cur_u + math.sin(ang_l) * plane_perp
        dir_r = math.cos(ang_r) * cur_u - math.sin(ang_r) * plane_perp

        len_l = length * float(rng.uniform(0.72, 0.92))
        len_r = length * float(rng.uniform(0.72, 0.92))
        _grow(cur, dir_l, r_l, v_l, len_l, depth - 1)
        _grow(cur, dir_r, r_r, v_r, len_r, depth - 1)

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
                    if rx * rx + ry * ry + rz * rz <= outer * outer:
                        if labels[iz, iy, ix] != blood_label:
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
        float(dz),
        float(dy),
        float(dx),
        float(x_min_um),
        float(y_min_um),
        WALL_LABEL,
        BLOOD_LABEL,
    )
