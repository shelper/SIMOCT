"""Realistic bulk tissue motion artifacts and phase jitter across the scan timeline."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from octsim.config.schema import MotionArtifactConfig, OpticsScanConfig, SourceConfig
from octsim.motion.pose import PoseFunction, evaluate_pose, matrices


@dataclass
class MotionTrajectory:
    """Exact per-A-line scan timestamps and motion artifacts (length = total A-lines)."""

    t_s: np.ndarray  # (N_bscan, N_x) wall-clock timestamp per A-line (s)
    dx_um: np.ndarray  # (N_bscan, N_x) lateral x tissue displacement (um)
    dy_um: np.ndarray  # (N_bscan, N_x) lateral y tissue displacement (um)
    dz_um: np.ndarray  # (N_bscan, N_x) axial z tissue displacement (um)
    phase_jitter_rad: np.ndarray  # (N_bscan, N_x) SS-OCT k-clock phase jitter (rad)
    scan_x_um: np.ndarray  # (N_x,) nominal fast-scan beam x coordinates (um)
    scan_y_um: np.ndarray  # (N_bscan,) nominal slow-scan beam y coordinates (um)
    bscan_repeat_idx: np.ndarray  # (N_bscan,) repeat index within each y location
    bscan_y_idx: np.ndarray  # (N_bscan,) slow-axis y index

    poses: np.ndarray  # (B,X,7) at line midpoint
    sample_poses: np.ndarray  # (B,X,N,7) at integration nodes
    sample_times: np.ndarray  # (B,X,N)
    sample_x_um: np.ndarray  # (X,N)
    weights: np.ndarray  # (N,) exposure weights or (n_k,) right-node fractions
    sweep_right: np.ndarray  # (n_k,) upper node indices, empty for simultaneous exposures
    legacy_translation: bool  # preserve fixed-envelope translation for legacy artifacts
    translation_rate: np.ndarray  # (B,X,3) in µm/s
    rotation_rate: np.ndarray  # (B,X,3) in lab rad/s


def _protocol(optics, fov_y_um):
    nx = optics.effective_n_alines
    x = np.linspace(-0.5 * optics.fov_x_um, 0.5 * optics.fov_x_um, nx) if nx > 1 else np.zeros(1)
    span = fov_y_um or 0.0
    y = np.linspace(-0.5 * span, 0.5 * span, optics.n_y) if optics.n_y > 1 else np.zeros(1)
    repeats = optics.total_bscans // optics.n_y
    period = nx * optics.dt_aline_s / optics.flyback_duty_cycle
    if repeats > 1:
        if optics.inter_bscan_dt_s + 1e-12 < period:
            raise ValueError("Repeat interval shorter than B-scan including flyback")
        period = optics.inter_bscan_dt_s
    iy = np.repeat(np.arange(optics.n_y, dtype=np.int32), repeats)
    ir = np.tile(np.arange(repeats, dtype=np.int32), optics.n_y)
    starts = np.arange(len(iy))[:, None] * period + np.arange(nx) * optics.dt_aline_s
    return starts, x, y[iy], iy, ir


def _integration_nodes(optics, source):
    offsets = source.sample_offsets_s if source is not None else None
    if offsets is not None:
        if source.sweep_nodes < 2:
            raise ValueError("At least two sweep nodes are required")
        if optics.exposure_s:
            raise ValueError("Choose a simultaneous exposure or swept sample offsets")
        t = np.asarray(offsets, dtype=float)
        if t.shape != (source.n_k,) or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
            raise ValueError("sample_offsets_s must give n_k strictly increasing times")
        if t[0] < 0 or t[-1] > optics.dt_aline_s + 1e-15:
            raise ValueError("Sweep must fit inside one A-line")
        # Linear interpolation between complex fields evaluated with common photon streams.
        nodes = t[np.rint(np.linspace(0, len(t) - 1, min(source.sweep_nodes, len(t)))).astype(int)]
        hi = np.clip(np.searchsorted(nodes, t), 1, len(nodes) - 1)
        weights = (t - nodes[hi - 1]) / (nodes[hi] - nodes[hi - 1])
        return nodes, weights, hi, 0.5 * (t[0] + t[-1]), t[-1]
    duration = optics.exposure_s
    if not 0 <= duration <= optics.dt_aline_s + 1e-15:
        raise ValueError("Exposure must fit inside one A-line")
    nodes, weights = np.polynomial.legendre.leggauss(optics.exposure_samples if duration else 1)
    return (nodes + 1) * duration / 2, weights / 2, np.empty(0, dtype=int), duration / 2, duration


def generate_motion_trajectory(
    optics: OpticsScanConfig,
    motion: MotionArtifactConfig,
    seed: int = 0,
    fov_y_um: float | None = None,
    *,
    source: SourceConfig | None = None,
    pose_fn: PoseFunction | None = None,
) -> MotionTrajectory:
    starts, x, y, iy, ir = _protocol(optics, fov_y_um)
    nodes, weights, right_nodes, mid, finish = _integration_nodes(optics, source)
    center = starts + mid
    times = starts[..., None] + nodes
    speed = optics.dx_scan_um / optics.dt_aline_s if optics.beam_motion == "continuous" else 0.0
    sample_x = x[:, None] + (nodes - mid) * speed
    stop = starts[-1, -1] + finish
    # Evaluate derivatives on a short physical interval including at the endpoints.
    h = optics.dt_aline_s * 0.01
    # For one instantaneous A-line at t=0, take a forward difference.
    # A zero-length stencil would force every velocity to zero.
    if stop == 0.0:
        stop = h
    left, right = np.maximum(0, center - h), np.minimum(stop, center + h)
    all_times = np.concatenate((center[..., None], left[..., None], right[..., None], times), axis=-1)
    poses = evaluate_pose(motion, all_times, pose_fn, (0.0, stop))
    legacy = poses is None and motion.enabled
    if poses is None:
        poses = np.zeros((*all_times.shape, 7))
        poses[..., 3] = 1.0
        if motion.enabled:
            poses[..., :3] = _artifact_translations(motion, all_times, seed)
    dt = (right - left)[..., None]
    linear = (poses[:, :, 2, :3] - poses[:, :, 1, :3]) / dt
    rot = matrices(poses[:, :, 1:3])
    change = rot[:, :, 1] @ rot[:, :, 0].swapaxes(-1, -2)
    angular = Rotation.from_matrix(change.reshape(-1, 3, 3)).as_rotvec().reshape(linear.shape) / dt
    # Detector jitter has a separate random stream and is independent of the pose source.
    jitter = np.random.default_rng(seed + 3713).normal(0, motion.phase_jitter_std_rad, center.shape)
    return MotionTrajectory(
        center,
        *np.moveaxis(poses[:, :, 0, :3], -1, 0),
        jitter,
        x,
        y,
        ir,
        iy,
        poses[:, :, 0],
        poses[:, :, 3:],
        times,
        sample_x,
        weights,
        right_nodes,
        legacy,
        linear,
        angular,
    )


def _artifact_translations(motion, times, seed):
    rng = np.random.default_rng(seed + 9973)
    t_flat = times.ravel()
    # Axial bulk motion: respiration + cardiac + linear drift + high-freq vibration
    dz_flat = (
        motion.axial_resp_amp_um * np.sin(2.0 * math.pi * motion.axial_resp_hz * t_flat)
        + motion.axial_cardiac_amp_um
        * (
            0.7 * np.sin(2.0 * math.pi * motion.axial_cardiac_hz * t_flat)
            + 0.3 * np.sin(4.0 * math.pi * motion.axial_cardiac_hz * t_flat + 0.6)
        )
        + motion.axial_drift_um_s * t_flat
    )
    if motion.axial_vib_std_um > 0.0:
        dz_flat = dz_flat + np.repeat(rng.normal(0.0, motion.axial_vib_std_um, size=times.shape[:2]), times.shape[-1])

    # Lateral drift
    dx_flat = motion.lateral_drift_x_um_s * t_flat
    dy_flat = motion.lateral_drift_y_um_s * t_flat

    # Stochastic microsaccades (Poisson jumps creating classic C-scan OCTA white stripes)
    if motion.microsaccade_rate_hz > 0.0 and motion.microsaccade_amp_um > 0.0:
        total_t = float(t_flat.max() - t_flat.min())
        n_events = int(rng.poisson(motion.microsaccade_rate_hz * max(total_t, 0.0)))
        if n_events > 0:
            ev_times = np.sort(rng.uniform(t_flat.min(), t_flat.max(), size=n_events))
            for te in ev_times:
                angle = float(rng.uniform(0.0, 2.0 * math.pi))
                amp = float(motion.microsaccade_amp_um * rng.uniform(0.5, 1.5))
                # Step jump + slow partial recovery (exponential decay over 15 ms)
                dt_ev = t_flat - te
                active = dt_ev >= 0.0
                pulse = np.zeros_like(t_flat)
                pulse[active] = np.exp(-dt_ev[active] / 0.015)
                dx_flat = dx_flat + amp * math.cos(angle) * pulse
                dy_flat = dy_flat + amp * math.sin(angle) * pulse

    return np.stack((dx_flat, dy_flat, dz_flat), axis=-1).reshape(*times.shape, 3)
