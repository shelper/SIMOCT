"""Unified 3D phantom scene, Mie material table packing, particle cloud, and ground-truth extractor."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from octsim.config.schema import SimulationConfig
from octsim.optics.mie import MieProperties, compute_mie_properties
from octsim.phantom.importer import (
    load_centerline_json,
    load_centerline_swc,
    load_labeled_volume,
)
from octsim.phantom.manifest import load_manifest
from octsim.phantom.tissue import BG_LABEL, BLOOD_LABEL, WALL_LABEL, build_layered_tissue
from octsim.phantom.vessels import (
    VesselSegment,
    build_explicit_vessels,
    generate_stochastic_vessels,
    generate_vascular_tree,
    rasterize_segments_to_volume,
)


@dataclass
class MaterialTable:
    """Contiguous float64 material lookup tables indexed by uint8 voxel label (0..255)."""

    n_medium: np.ndarray        # (256,)
    mu_a_um_inv: np.ndarray     # (256,)
    mu_s_um_inv: np.ndarray     # (256,)
    r_eff_um: np.ndarray        # (256,)
    tt_params: np.ndarray       # (256, 5) [gf, gb, alpha_f, alpha_b, C]
    is_dynamic: np.ndarray      # (256,) bool
    # Optional multi-anchor spectral arrays: shape (n_anchors, 256, ...)
    anchor_wl_um: np.ndarray
    mu_s_anchors: np.ndarray    # (n_anchors, 256)
    tt_anchors: np.ndarray      # (n_anchors, 256, 5)
    r_eff_anchors: np.ndarray   # (n_anchors, 256)
    mie_by_label: dict[int, MieProperties]


@dataclass
class ScattererCloud:
    """Explicit 3D static and dynamic scatterers for particle-fixed Monte Carlo."""

    static_pos_um: np.ndarray     # (N_stat, 3) [x, y, z]
    static_amp: np.ndarray        # (N_stat,) relative scattering amplitude modifier

    # Dynamic scatterers in vessel segments (exact periodic analytical advection)
    dyn_pos0_um: np.ndarray       # (N_dyn, 3) [x, y, z] at t = 0
    dyn_vel_um_s: np.ndarray      # (N_dyn, 3) [vx, vy, vz] mean velocity vector
    dyn_seg_idx: np.ndarray       # (N_dyn,) int32 (-1 if voxel-only imported blood)
    dyn_s0_um: np.ndarray         # (N_dyn,) axial position along segment at t = 0
    dyn_r_perp_um: np.ndarray     # (N_dyn, 3) radial offset vector from segment axis
    dyn_speed_um_s: np.ndarray    # (N_dyn,) signed flow speed along segment axis
    dyn_amp: np.ndarray           # (N_dyn,)

    # Packed segment geometry for exact periodic wrapping in Numba/Python
    seg_p0_um: np.ndarray         # (N_seg, 3)
    seg_dir: np.ndarray           # (N_seg, 3)
    seg_len_um: np.ndarray        # (N_seg,)
    seg_pulsatility: np.ndarray   # (N_seg,)
    seg_hr_hz: np.ndarray         # (N_seg,)


@dataclass
class PhantomPreview:
    """Voxel and optical data shared by the workbench preview and full simulation."""

    labels: np.ndarray            # uint8 (Nz, Ny, Nx)
    velocity_um_s: np.ndarray     # float32 (3, Nz, Ny, Nx)
    heterogeneity: np.ndarray     # float32 (Nz, Ny, Nx)
    dn_field: np.ndarray          # float32 (Nz, Ny, Nx)
    voxel_size_um: tuple[float, float, float]
    x_min_um: float
    y_min_um: float
    segments: list[VesselSegment]
    materials: MaterialTable
    segment_ids: np.ndarray | None = field(default=None, kw_only=True)
    z_origin_um: float = field(default=0., kw_only=True)
    inlet: np.ndarray | None = field(default=None, kw_only=True)
    outlet: np.ndarray | None = field(default=None, kw_only=True)
    region_ids: dict[int,int] | None = field(default=None, kw_only=True)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.labels.shape  # type: ignore[return-value]

    @property
    def x_max_um(self) -> float:
        return self.x_min_um + self.labels.shape[2] * self.voxel_size_um[2]

    @property
    def y_max_um(self) -> float:
        return self.y_min_um + self.labels.shape[1] * self.voxel_size_um[1]

    @property
    def z_max_um(self) -> float:
        return self.z_origin_um + self.labels.shape[0] * self.voxel_size_um[0]


@dataclass
class Phantom3D(PhantomPreview):
    """Complete Monte Carlo scene including individual scattering particles."""

    scatterers: ScattererCloud


def _build_material_table(cfg: SimulationConfig) -> MaterialTable:
    n_anchors = max(1, cfg.engine.n_anchor_wavelengths)
    if n_anchors == 1:
        anchor_wl = np.array([cfg.source.center_wavelength_um], dtype=np.float64)
    else:
        anchor_wl = np.linspace(
            cfg.source.lambda_min_um, cfg.source.lambda_max_um, n_anchors, dtype=np.float64
        )
    mid = n_anchors // 2

    n_med = np.full(256, cfg.tissue.n_background, dtype=np.float64)
    mu_a = np.zeros(256, dtype=np.float64)
    mu_s_anc = np.zeros((n_anchors, 256), dtype=np.float64)
    r_eff_anc = np.zeros((n_anchors, 256), dtype=np.float64)
    tt_anc = np.zeros((n_anchors, 256, 5), dtype=np.float64)
    tt_anc[:, :, 4] = 1.0
    is_dyn = np.zeros(256, dtype=np.bool_)
    mie_map: dict[int, MieProperties] = {}

    for idx, layer in enumerate(cfg.tissue.layers, start=1):
        n_med[idx] = layer.n_medium
        mu_a[idx] = layer.mu_a_mm_inv * 1e-3
        mie = compute_mie_properties(
            diameter_um=layer.particle_diameter_um,
            n_particle=layer.particle_n,
            n_medium=layer.n_medium,
            number_density_um3=layer.number_density_um3,
            wavelengths_um=anchor_wl,
            mu_s_override_um_inv=None if layer.mu_s_override_mm_inv is None else layer.mu_s_override_mm_inv * 1e-3,
            g_override=layer.g_override,
        )
        mie_map[idx] = mie
        mu_s_anc[:, idx] = mie.mu_s_um_inv
        r_eff_anc[:, idx] = mie.r_eff_um
        tt_anc[:, idx, :] = mie.tt_params

    # Vessel wall inherits deepest tissue layer properties with configurable scattering boost
    ref_idx = max(1, len(cfg.tissue.layers))
    n_med[WALL_LABEL] = n_med[ref_idx]
    mu_a[WALL_LABEL] = mu_a[ref_idx]
    mu_s_anc[:, WALL_LABEL] = mu_s_anc[:, ref_idx] * cfg.flow.wall_mu_s_factor
    r_eff_anc[:, WALL_LABEL] = r_eff_anc[:, ref_idx]
    tt_anc[:, WALL_LABEL, :] = tt_anc[:, ref_idx, :]

    # Blood dynamic scatterers
    blood_mie = compute_mie_properties(
        diameter_um=cfg.flow.blood_particle_diameter_um,
        n_particle=cfg.flow.blood_particle_n,
        n_medium=cfg.flow.blood_n_medium,
        number_density_um3=cfg.flow.blood_density_um3,
        wavelengths_um=anchor_wl,
        mu_s_override_um_inv=None
        if cfg.flow.blood_mu_s_override_mm_inv is None
        else cfg.flow.blood_mu_s_override_mm_inv * 1e-3,
        g_override=cfg.flow.blood_g_override,
    )
    mie_map[BLOOD_LABEL] = blood_mie
    n_med[BLOOD_LABEL] = cfg.flow.blood_n_medium
    mu_a[BLOOD_LABEL] = cfg.flow.blood_mu_a_mm_inv * 1e-3
    mu_s_anc[:, BLOOD_LABEL] = blood_mie.mu_s_um_inv
    r_eff_anc[:, BLOOD_LABEL] = blood_mie.r_eff_um
    tt_anc[:, BLOOD_LABEL, :] = blood_mie.tt_params
    is_dyn[BLOOD_LABEL] = True

    return MaterialTable(
        n_medium=n_med,
        mu_a_um_inv=mu_a,
        mu_s_um_inv=mu_s_anc[mid].copy(),
        r_eff_um=r_eff_anc[mid].copy(),
        tt_params=tt_anc[mid].copy(),
        is_dynamic=is_dyn,
        anchor_wl_um=anchor_wl,
        mu_s_anchors=mu_s_anc,
        tt_anchors=tt_anc,
        r_eff_anchors=r_eff_anc,
        mie_by_label=mie_map,
    )


def _sample_static_scatterers(
    labels: np.ndarray,
    heterogeneity: np.ndarray,
    cfg: SimulationConfig,
    voxel_size_um: tuple[float, float, float],
    x_min_um: float,
    y_min_um: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample explicit static tissue scatterers with heterogeneity-modulated density."""
    dz, dy, dx = voxel_size_um
    vox_vol = dz * dy * dx
    eta = cfg.tissue.heterogeneity_level

    pos_chunks: list[np.ndarray] = []
    amp_chunks: list[np.ndarray] = []

    target_total = 0
    layer_densities: dict[int, float] = {}
    for idx, layer in enumerate(cfg.tissue.layers, start=1):
        layer_densities[idx] = layer.number_density_um3
    if cfg.tissue.layers:
        layer_densities[WALL_LABEL] = cfg.tissue.layers[-1].number_density_um3 * cfg.flow.wall_mu_s_factor

    # Estimate total particle count to apply cap cleanly (preserving relative density ratios)
    for lbl, rho in layer_densities.items():
        if rho <= 0.0:
            continue
        count = int(np.sum(labels == lbl))
        target_total += int(round(count * vox_vol * rho))

    density_scale = 1.0
    if target_total > cfg.engine.max_static_particles and target_total > 0:
        density_scale = cfg.engine.max_static_particles / float(target_total)

    for lbl, rho in layer_densities.items():
        if rho <= 0.0:
            continue
        iz, iy, ix = np.nonzero(labels == lbl)
        if len(iz) == 0:
            continue
        h_vals = heterogeneity[iz, iy, ix].astype(np.float64)
        mod = np.clip(1.0 + eta * h_vals, 0.10, 3.0)
        mean_mod = float(np.mean(mod))
        if mean_mod > 1e-12:
            mod /= mean_mod
        lam = vox_vol * rho * density_scale * mod
        counts = rng.poisson(lam)
        n_part = int(np.sum(counts))
        if n_part <= 0:
            continue
        rep_ix = np.repeat(ix, counts)
        rep_iy = np.repeat(iy, counts)
        rep_iz = np.repeat(iz, counts)
        rep_h = np.repeat(h_vals, counts)
        px = x_min_um + (rep_ix + rng.random(n_part)) * dx
        py = y_min_um + (rep_iy + rng.random(n_part)) * dy
        pz = (rep_iz + rng.random(n_part)) * dz
        pos_chunks.append(np.column_stack([px, py, pz]))
        # Subtle log-normal scatterer size/reflectivity variance + heterogeneity modulation
        amp = np.clip(1.0 + 0.5 * eta * rep_h, 0.2, 2.5) * rng.lognormal(0.0, 0.25, size=n_part)
        # Correct the second moment of the log-normal size fluctuations.
        # Thinning by f needs 1/sqrt(f) field weight for diffuse power.
        amp_chunks.append(amp * (math.exp(-0.25**2) / math.sqrt(density_scale)))

    if not pos_chunks:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
    positions = np.vstack(pos_chunks)
    amplitudes = np.concatenate(amp_chunks)
    cap = cfg.engine.max_static_particles
    # The Poisson draw can overshoot the cap even with density_scale.
    if len(positions) > cap:
        keep = rng.choice(len(positions), size=cap, replace=False)
        amplitudes = amplitudes[keep] * math.sqrt(len(positions) / cap)
        positions = positions[keep]
    return positions, amplitudes


def _sample_dynamic_scatterers(
    segments: list[VesselSegment],
    labels: np.ndarray,
    velocity_um_s: np.ndarray,
    cfg: SimulationConfig,
    voxel_size_um: tuple[float, float, float],
    x_min_um: float,
    y_min_um: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample explicit dynamic blood particles with exact periodic axial advection data."""
    rho = cfg.flow.blood_density_um3
    n_seg = len(segments)
    if n_seg > 0:
        seg_p0 = np.ascontiguousarray([s.p0_um for s in segments], dtype=np.float64)
        seg_dir = np.ascontiguousarray([s.direction for s in segments], dtype=np.float64)
        seg_len = np.ascontiguousarray([max(s.length_um, 1e-6) for s in segments], dtype=np.float64)
        seg_puls = np.ascontiguousarray([s.pulsatility_amp for s in segments], dtype=np.float64)
        seg_hr = np.ascontiguousarray([s.heart_rate_hz for s in segments], dtype=np.float64)

        vols = np.array([math.pi * s.radius_um**2 * max(s.length_um, 1e-6) for s in segments], dtype=np.float64)
        counts = np.round(vols * rho).astype(np.int64)
        total = int(np.sum(counts))
        cap = cfg.engine.max_dynamic_particles
        weight = math.exp(-0.2**2)
        if total > cap:
            counts = rng.multinomial(cap, counts / total)
            weight *= math.sqrt(total / cap)

        pos_list, vel_list, sidx_list, s0_list, rperp_list, spd_list, amp_list = [], [], [], [], [], [], []
        for idx, s in enumerate(segments):
            cnt = int(counts[idx])
            if cnt <= 0:
                continue
            u = seg_dir[idx]
            ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            e1 = np.cross(u, ref)
            e1 /= max(np.linalg.norm(e1), 1e-12)
            e2 = np.cross(u, e1)

            length = seg_len[idx]
            s0 = rng.uniform(0.0, length, size=cnt)
            r_norm = np.sqrt(rng.uniform(0.0, 1.0, size=cnt))
            ang = rng.uniform(0.0, 2.0 * math.pi, size=cnt)
            r_mag = r_norm * s.radius_um
            r_perp = (r_mag * np.cos(ang))[:, None] * e1[None, :] + (r_mag * np.sin(ang))[:, None] * e2[None, :]
            pos = s.p0_um[None, :] + s0[:, None] * u[None, :] + r_perp
            spd = s.v_peak_um_s * (1.0 - r_norm**s.profile_power)
            vel = spd[:, None] * u[None, :]

            pos_list.append(pos)
            vel_list.append(vel)
            sidx_list.append(np.full(cnt, idx, dtype=np.int32))
            s0_list.append(s0)
            rperp_list.append(r_perp)
            spd_list.append(spd)
            amp_list.append(weight * rng.lognormal(0.0, 0.2, size=cnt))

        if pos_list:
            return (
                np.ascontiguousarray(np.vstack(pos_list), dtype=np.float64),
                np.ascontiguousarray(np.vstack(vel_list), dtype=np.float64),
                np.ascontiguousarray(np.concatenate(sidx_list), dtype=np.int32),
                np.ascontiguousarray(np.concatenate(s0_list), dtype=np.float64),
                np.ascontiguousarray(np.vstack(rperp_list), dtype=np.float64),
                np.ascontiguousarray(np.concatenate(spd_list), dtype=np.float64),
                np.ascontiguousarray(np.concatenate(amp_list), dtype=np.float64),
                seg_p0,
                seg_dir,
                seg_len,
                seg_puls,
                seg_hr,
            )

    # Fallback: voxel-based imported blood volume (no parametric segments)
    iz, iy, ix = np.nonzero(labels == BLOOD_LABEL)
    dz, dy, dx = voxel_size_um
    total = int(round(len(iz) * dz * dy * dx * rho))
    if total == 0 or n_seg:
        empty3 = np.zeros((0, 3), dtype=np.float64)
        empty1 = np.zeros(0, dtype=np.float64)
        return (
            empty3, empty3, np.zeros(0, dtype=np.int32), empty1, empty3, empty1, empty1,
            empty3, empty3, empty1, empty1, empty1,
        )
    n_part = min(cfg.engine.max_dynamic_particles, total)
    chosen = rng.choice(len(iz), size=n_part, replace=True)
    cz, cy, cx = iz[chosen], iy[chosen], ix[chosen]
    px = x_min_um + (cx + rng.random(n_part)) * dx
    py = y_min_um + (cy + rng.random(n_part)) * dy
    pz = (cz + rng.random(n_part)) * dz
    pos = np.ascontiguousarray(np.column_stack([px, py, pz]), dtype=np.float64)
    vel = np.ascontiguousarray(velocity_um_s[:, cz, cy, cx].T, dtype=np.float64)
    spd = np.linalg.norm(vel, axis=1)
    return (
        pos,
        vel,
        np.full(n_part, -1, dtype=np.int32),
        np.zeros(n_part, dtype=np.float64),
        np.zeros((n_part, 3), dtype=np.float64),
        spd,
        math.exp(-0.2**2) * math.sqrt(total / n_part) * rng.lognormal(0.0, 0.2, size=n_part),
        np.zeros((0, 3), dtype=np.float64),
        np.zeros((0, 3), dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
    )


def advance_dynamic_particles(
    cloud: ScattererCloud,
    t_s: float,
    diffusion_um2_s: float,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact dynamic particle positions and velocities at timestamp t_s.

    Uses periodic inflow wrapping s(t) = (s0 + disp(t)) % L for segment-based vessels
    so particle density stays strictly stationary with zero boundary pile-up.
    """
    n_dyn = cloud.dyn_pos0_um.shape[0]
    if n_dyn == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    pos = cloud.dyn_pos0_um.copy()
    vel = cloud.dyn_vel_um_s.copy()

    seg_mask = cloud.dyn_seg_idx >= 0
    if np.any(seg_mask):
        sidx = cloud.dyn_seg_idx[seg_mask]
        puls = cloud.seg_pulsatility[sidx]
        hr = cloud.seg_hr_hz[sidx]
        # Exact time integral of (1 + A * sin(2*pi*f*t)) from 0 to t_s
        omega = 2.0 * math.pi * hr
        int_factor = np.where(
            puls > 0.0,
            t_s + puls * (1.0 - np.cos(omega * t_s)) / np.maximum(omega, 1e-12),
            t_s,
        )
        inst_factor = 1.0 + puls * np.sin(omega * t_s)
        disp = cloud.dyn_speed_um_s[seg_mask] * int_factor
        length = cloud.seg_len_um[sidx]
        s_new = np.mod(cloud.dyn_s0_um[seg_mask] + disp, length)
        sdir = cloud.seg_dir[sidx]
        pos[seg_mask] = cloud.seg_p0_um[sidx] + s_new[:, None] * sdir + cloud.dyn_r_perp_um[seg_mask]
        vel[seg_mask] = (cloud.dyn_speed_um_s[seg_mask] * inst_factor)[:, None] * sdir

    vox_mask = ~seg_mask
    if np.any(vox_mask):
        pos[vox_mask] = cloud.dyn_pos0_um[vox_mask] + cloud.dyn_vel_um_s[vox_mask] * t_s

    if diffusion_um2_s > 0.0 and t_s > 0.0 and rng is not None:
        sigma_br = math.sqrt(2.0 * diffusion_um2_s * t_s)
        pos += rng.normal(0.0, sigma_br, size=pos.shape)

    return np.ascontiguousarray(pos, dtype=np.float64), np.ascontiguousarray(vel, dtype=np.float64)


def build_phantom_preview(cfg: SimulationConfig, *, rng: np.random.Generator | None = None) -> PhantomPreview:
    """Build the exact tissue and vessel volumes without sampling Monte Carlo particles."""
    if rng is None:
        rng = np.random.default_rng(cfg.engine.seed)
    return _preview(cfg, rng)[0]


def _preview(cfg, rng):
    ext = cfg.flow.external
    segment_ids = None
    if ext.enabled and ext.kind == "manifest":
        cfg, labels, velocity, dn, origin, inlet, outlet, mapping = load_manifest(cfg)
        return PhantomPreview(
            labels, velocity, np.zeros_like(dn), dn, cfg.tissue.voxel_size_um,
            origin[0], origin[1], [], _build_material_table(cfg), z_origin_um=origin[2],
            inlet=inlet, outlet=outlet, region_ids=mapping,
        ), cfg
    nz, ny, nx = cfg.tissue.grid_shape
    dz, dy, dx = cfg.tissue.voxel_size_um
    x_min_um = -0.5 * nx * dx
    y_min_um = -0.5 * ny * dy
    box_min = (x_min_um, y_min_um, cfg.optics.surface_z_um + 40.0)
    box_max = (x_min_um + nx * dx, y_min_um + ny * dy, max(box_min[2] + 50.0, nz * dz - 40.0))

    materials = _build_material_table(cfg)
    segments: list[VesselSegment] = []

    ext = cfg.flow.external
    if ext.enabled and ext.kind == "labeled_volume" and ext.path:
        labels, ext_vel = load_labeled_volume(ext, n_layers=len(cfg.tissue.layers))
        if labels.shape != cfg.tissue.grid_shape:
            # Respect external volume dimensions automatically
            nz, ny, nx = labels.shape
            x_min_um = -0.5 * nx * dx
            y_min_um = -0.5 * ny * dy
        het = np.zeros(labels.shape, dtype=np.float32)
        dn = np.zeros(labels.shape, dtype=np.float32)
        velocity = ext_vel if ext_vel is not None else np.zeros((3, *labels.shape), dtype=np.float32)
    else:
        labels, het, dn = build_layered_tissue(cfg.tissue, cfg.optics.surface_z_um, rng)
        velocity = np.zeros((3, nz, ny, nx), dtype=np.float32)

        if cfg.flow.explicit_vessels:
            segments.extend(build_explicit_vessels(cfg.flow.explicit_vessels))
        if cfg.flow.stochastic.enabled:
            segments.extend(
                generate_stochastic_vessels(
                    cfg.flow.stochastic, box_min, box_max, rng, existing_segments=segments
                )
            )
        if cfg.flow.tree.enabled:
            segments.extend(
                generate_vascular_tree(
                    cfg.flow.tree, box_min, box_max, rng, existing_segments=segments
                )
            )
        if ext.enabled and ext.path:
            if ext.kind == "centerline_swc":
                segments.extend(
                    load_centerline_swc(
                        ext.path,
                        scale_um=ext.scale_um,
                        default_peak_velocity_mm_s=ext.default_peak_velocity_mm_s,
                        wall_ratio=ext.wall_ratio,
                        profile_power=ext.profile_power,
                    )
                )
            elif ext.kind == "centerline_json":
                segments.extend(
                    load_centerline_json(
                        ext.path,
                        scale_um=ext.scale_um,
                        default_peak_velocity_mm_s=ext.default_peak_velocity_mm_s,
                        wall_ratio=ext.wall_ratio,
                        profile_power=ext.profile_power,
                    )
                )

        if any(seg.pulsatility_amp for seg in segments):
            segment_ids = np.full(labels.shape, -1, dtype=np.int32)
        rasterize_segments_to_volume(segments, labels, velocity, cfg.tissue.voxel_size_um,
                                     x_min_um, y_min_um, segment_ids)

    # Zero out refractive index fluctuation inside background air
    dn[labels == BG_LABEL] = 0.0

    return PhantomPreview(
        labels=labels,
        velocity_um_s=velocity,
        heterogeneity=het,
        dn_field=dn,
        voxel_size_um=cfg.tissue.voxel_size_um,
        x_min_um=x_min_um,
        y_min_um=y_min_um,
        segments=segments,
        segment_ids=segment_ids,
        materials=materials,
    ), cfg


def build_phantom(cfg: SimulationConfig) -> Phantom3D:
    """Continue the same random stream from geometry through particle sampling."""
    rng = np.random.default_rng(cfg.engine.seed)
    preview, cfg = _preview(cfg, rng)
    labels, het = preview.labels, preview.heterogeneity
    segments, velocity = preview.segments, preview.velocity_um_s
    x_min_um, y_min_um = preview.x_min_um, preview.y_min_um
    stat_pos, stat_amp = _sample_static_scatterers(
        labels, het, cfg, cfg.tissue.voxel_size_um, x_min_um, y_min_um, rng
    )
    (
        d_pos, d_vel, d_sidx, d_s0, d_rperp, d_spd, d_amp,
        seg_p0, seg_dir, seg_len, seg_puls, seg_hr,
    ) = _sample_dynamic_scatterers(
        segments, labels, velocity, cfg, cfg.tissue.voxel_size_um, x_min_um, y_min_um, rng
    )

    cloud = ScattererCloud(
        static_pos_um=stat_pos,
        static_amp=stat_amp,
        dyn_pos0_um=d_pos,
        dyn_vel_um_s=d_vel,
        dyn_seg_idx=d_sidx,
        dyn_s0_um=d_s0,
        dyn_r_perp_um=d_rperp,
        dyn_speed_um_s=d_spd,
        dyn_amp=d_amp,
        seg_p0_um=seg_p0,
        seg_dir=seg_dir,
        seg_len_um=seg_len,
        seg_pulsatility=seg_puls,
        seg_hr_hz=seg_hr,
    )

    return Phantom3D(**vars(preview), scatterers=cloud)


def extract_bscan_ground_truth(
    phantom: Phantom3D,
    x_coords_um: np.ndarray,
    y_um: float,
    z_opl_um: np.ndarray,
    dt_aline_s: float,
    lambda0_um: float,
    n_ref: float | None = None,
    *,
    motion_dx_um=0.0,
    motion_dy_um=0.0,
    motion_dz_um=0.0,
) -> dict[str, np.ndarray]:
    """Resample pixel-aligned 3D ground truth onto an OCT B-scan grid (Nz_oct, Nx).

    Maps physical voxel depth z_phys to optical path depth z_opl = integral n(z) dz
    so ground-truth vessel masks align closely with reconstructed OCT images.
    """
    nz_v, ny_v, nx_v = phantom.labels.shape
    dz, dy, dx = phantom.voxel_size_um
    # Use the same beam coordinates and one-way motion offset as transport.
    x = np.asarray(x_coords_um) - motion_dx_um
    y = np.broadcast_to(y_um - np.asarray(motion_dy_um), x.shape)
    offset = np.broadcast_to(phantom.materials.n_medium[0] * np.asarray(motion_dz_um), x.shape)
    ix = np.floor((x - phantom.x_min_um) / dx).astype(int)
    iy = np.floor((y - phantom.y_min_um) / dy).astype(int)
    gt_lbl = np.zeros((len(z_opl_um), len(x)), dtype=np.uint8)
    gt_vel = np.zeros((3, *gt_lbl.shape), dtype=np.float32)
    index = np.zeros(gt_lbl.shape, dtype=np.float64)
    for col, (i, j) in enumerate(zip(ix, iy, strict=True)):
        if not (0 <= i < nx_v and 0 <= j < ny_v):
            continue
        labels = phantom.labels[:, j, i]
        ri = phantom.materials.n_medium[labels] + phantom.dn_field[:, j, i]
        depth = z_opl_um - offset[col]
        # Voxel k occupies [top[k], bottom[k]). Outside the volume is background.
        k = np.searchsorted(np.cumsum(ri * dz), depth, side="right")
        valid = (depth >= 0) & (k < nz_v)
        rows = k[valid]
        gt_lbl[valid, col] = labels[rows]
        gt_vel[:, valid, col] = phantom.velocity_um_s[:, rows, j, i] * 1e-3
        index[valid, col] = ri[rows]

    vessel_mask = gt_lbl == BLOOD_LABEL
    speed = np.linalg.norm(gt_vel, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_theta = np.where(speed > 1e-9, gt_vel[2] / speed, 0.0)
    doppler_angle = np.where(
        vessel_mask & (speed > 1e-9),
        np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0))),
        np.nan,
    ).astype(np.float32)
    # Expected Doppler phase shift per adjacent A-line matching E_s = exp(-1j * k * OPL):
    # Downward flow (+vz) increases OPL by 2*n*vz*dt -> dphi = -4*pi*n*vz*dt/lambda0
    # Note: gt_vel[2] is in mm/s -> multiply by 1e3 to get um/s
    expected_dphi = (-4.0 * math.pi * (index if n_ref is None else n_ref) * (gt_vel[2] * 1e3) * dt_aline_s / lambda0_um).astype(np.float32)

    return {
        "tissue_labels": gt_lbl,
        "vessel_mask": vessel_mask,
        "velocity_mm_s": gt_vel,
        "speed_mm_s": speed.astype(np.float32),
        "doppler_angle_deg": doppler_angle,
        "expected_phase_shift_rad": expected_dphi,
    }
