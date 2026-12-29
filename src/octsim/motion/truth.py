"""Ground truth at the center of each A-line exposure."""

import hashlib

import numpy as np

from octsim.engines.geometry import ray_profile
from octsim.motion.pose import beam_frames
from octsim.phantom.tissue import BLOOD_LABEL


def phantom_identity(ph):
    """Fingerprint the realized physical scene independently of the scan and instrument."""
    h = hashlib.sha256()
    for value in (ph.shape, ph.voxel_size_um, ph.x_min_um, ph.y_min_um, ph.z_origin_um, ph.region_ids):
        h.update(repr(value).encode())
    for arr in (
        ph.labels,
        ph.dn_field,
        ph.velocity_um_s,
        ph.inlet,
        ph.outlet,
        ph.materials.n_medium,
        ph.materials.mu_a_um_inv,
        ph.materials.mu_s_anchors,
        ph.materials.tt_anchors,
        ph.materials.r_eff_anchors,
        *vars(ph.scatterers).values(),
    ):
        if arr is not None:
            h.update(np.ascontiguousarray(arr))
    return h.hexdigest()


def sample_truth(ph, traj, b, depths, cfg):
    """Use the same signed exterior OPL and local material chords as the forward pass."""
    shape = (len(depths), len(traj.scan_x_um))
    labels = np.zeros(shape, dtype=np.uint8)
    velocity = np.zeros((3, *shape), dtype=np.float32)
    intrinsic = np.zeros_like(velocity)
    phase = np.zeros(shape, dtype=np.float32)
    pivot = np.asarray(cfg.motion.pivot_um)
    origins, bases = beam_frames(traj.scan_x_um, traj.scan_y_um[b], traj.poses[b], pivot)
    origins[:, 2] -= ph.z_origin_um
    n_bg = ph.materials.n_medium[0]
    if ph.segment_ids is not None:
        amplitudes = np.array([seg.pulsatility_amp for seg in ph.segments])
        omega = 2 * np.pi * np.array([seg.heart_rate_hz for seg in ph.segments])
    for i, (origin, rotation) in enumerate(zip(origins, bases, strict=True)):
        ray = ray_profile(
            origin,
            rotation[2],
            ph.labels,
            ph.materials.n_medium,
            ph.dn_field,
            *ph.voxel_size_um,
            ph.x_min_um,
            ph.y_min_um,
        )
        if not len(ray):
            continue
        end = ray[:, 2] + ray[:, 1] * ray[:, 3]
        mask = (depths >= ray[0, 2]) & (depths < end[-1])
        rows = ray[np.searchsorted(end, depths[mask], side="right")]
        lab_z = rows[:, 0] + (depths[mask] - rows[:, 2]) / rows[:, 3]
        tissue = rows[:, 4] != 0
        cells = tuple(rows[:, 5:8].astype(int).T)
        labels[mask, i] = rows[:, 4]
        flow = rotation @ ph.velocity_um_s[(slice(None), *cells)]
        if ph.segment_ids is not None:
            seg = ph.segment_ids[cells]
            flow *= 1.0 + amplitudes[seg] * np.sin(omega[seg] * traj.t_s[b, i])
        radius = np.column_stack(
            (np.full_like(lab_z, traj.scan_x_um[i]), np.full_like(lab_z, traj.scan_y_um[b]), lab_z)
        )
        radius -= pivot + traj.poses[b, i, :3]
        bulk = np.cross(traj.rotation_rate[b, i], radius) + traj.translation_rate[b, i]
        intrinsic[:, mask, i] = 1e-3 * flow
        velocity[:, mask, i] = 1e-3 * (bulk.T + flow) * tissue
        # Local Doppler prediction. Rigid displacement changes the exterior path.
        phase[mask, i] = (
            -4
            * np.pi
            * cfg.optics.dt_aline_s
            / cfg.source.center_wavelength_um
            * (flow[2] * rows[:, 3] + bulk[:, 2] * n_bg)
            * tissue
        )
    speed = np.linalg.norm(velocity, axis=0)
    angle = np.full(shape, np.nan, dtype=np.float32)
    valid = (labels == BLOOD_LABEL) & (speed > 1e-9)
    angle[valid] = np.degrees(np.arccos(np.clip(velocity[2][valid] / speed[valid], -1, 1)))
    return dict(
        tissue_labels=labels,
        vessel_mask=labels == BLOOD_LABEL,
        velocity_mm_s=velocity,
        intrinsic_velocity_mm_s=intrinsic,
        speed_mm_s=speed,
        doppler_angle_deg=angle,
        expected_phase_shift_rad=phase,
    )
