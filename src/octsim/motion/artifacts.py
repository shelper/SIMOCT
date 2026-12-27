"""Realistic bulk tissue motion artifacts and phase jitter across the scan timeline."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from octsim.config.schema import MotionArtifactConfig, OpticsScanConfig


@dataclass
class MotionTrajectory:
    """Exact per-A-line scan timestamps and motion artifacts (length = total A-lines)."""

    t_s: np.ndarray              # (N_bscan, N_x) wall-clock timestamp per A-line (s)
    dx_um: np.ndarray            # (N_bscan, N_x) lateral x tissue displacement (um)
    dy_um: np.ndarray            # (N_bscan, N_x) lateral y tissue displacement (um)
    dz_um: np.ndarray            # (N_bscan, N_x) axial z tissue displacement (um)
    phase_jitter_rad: np.ndarray # (N_bscan, N_x) SS-OCT k-clock phase jitter (rad)
    scan_x_um: np.ndarray        # (N_x,) nominal fast-scan beam x coordinates (um)
    scan_y_um: np.ndarray        # (N_bscan,) nominal slow-scan beam y coordinates (um)
    bscan_repeat_idx: np.ndarray # (N_bscan,) repeat index within each y location
    bscan_y_idx: np.ndarray      # (N_bscan,) slow-axis y index


def generate_motion_trajectory(
    optics: OpticsScanConfig,
    motion: MotionArtifactConfig,
    seed: int = 0,
    fov_y_um: float | None = None,
) -> MotionTrajectory:
    """Build exact scan timeline and synthesize bulk motion + microsaccades + jitter."""
    nx = optics.effective_n_alines
    dt_a = optics.dt_aline_s
    x_coords = np.linspace(-0.5 * optics.fov_x_um, 0.5 * optics.fov_x_um, nx, dtype=np.float64)

    n_bscan = optics.total_bscans
    t_s = np.zeros((n_bscan, nx), dtype=np.float64)
    y_coords = np.zeros(n_bscan, dtype=np.float64)
    y_idx_arr = np.zeros(n_bscan, dtype=np.int32)
    rep_idx_arr = np.zeros(n_bscan, dtype=np.int32)

    bscan_dur = nx * dt_a
    frame_period = max(bscan_dur / max(optics.flyback_duty_cycle, 0.05), bscan_dur)
    a_offsets = np.arange(nx, dtype=np.float64) * dt_a

    y_span = float(fov_y_um) if fov_y_um is not None else 0.0
    y_grid = (
        np.linspace(-0.5 * y_span, 0.5 * y_span, optics.n_y, dtype=np.float64)
        if optics.n_y > 1 and y_span > 0.0
        else np.zeros(optics.n_y, dtype=np.float64)
    )
    if optics.scan_mode == "bscan_doppler":
        n_rep = 1
    elif optics.scan_mode == "bm_scan_octa":
        n_rep = max(2, optics.n_bscan_repeats)
    else:
        n_rep = optics.n_bscan_repeats

    b = 0
    t_cursor = 0.0
    for iy in range(optics.n_y):
        for r in range(n_rep):
            t_s[b] = t_cursor + a_offsets
            y_coords[b] = y_grid[iy]
            y_idx_arr[b] = iy
            rep_idx_arr[b] = r
            b += 1
            if optics.scan_mode == "bm_scan_octa":
                t_cursor += optics.inter_bscan_dt_s
            elif n_rep > 1:
                t_cursor += max(optics.inter_bscan_dt_s, frame_period)
            else:
                t_cursor += frame_period

    if not motion.enabled:
        zeros = np.zeros_like(t_s)
        return MotionTrajectory(
            t_s=t_s,
            dx_um=zeros.copy(),
            dy_um=zeros.copy(),
            dz_um=zeros.copy(),
            phase_jitter_rad=zeros.copy(),
            scan_x_um=x_coords,
            scan_y_um=y_coords,
            bscan_repeat_idx=rep_idx_arr,
            bscan_y_idx=y_idx_arr,
        )

    rng = np.random.default_rng(seed + 9973)
    t_flat = t_s.ravel()

    # Axial bulk motion: respiration + cardiac + linear drift + high-freq vibration
    dz_flat = (
        motion.axial_resp_amp_um * np.sin(2.0 * math.pi * motion.axial_resp_hz * t_flat)
        + motion.axial_cardiac_amp_um * (
            0.7 * np.sin(2.0 * math.pi * motion.axial_cardiac_hz * t_flat)
            + 0.3 * np.sin(4.0 * math.pi * motion.axial_cardiac_hz * t_flat + 0.6)
        )
        + motion.axial_drift_um_s * t_flat
    )
    if motion.axial_vib_std_um > 0.0:
        dz_flat = dz_flat + rng.normal(0.0, motion.axial_vib_std_um, size=t_flat.shape)

    # Lateral drift
    dx_flat = motion.lateral_drift_x_um_s * t_flat
    dy_flat = motion.lateral_drift_y_um_s * t_flat

    # Stochastic microsaccades (Poisson jumps creating classic C-scan OCTA white stripes)
    if motion.microsaccade_rate_hz > 0.0 and motion.microsaccade_amp_um > 0.0:
        total_t = float(t_flat[-1] - t_flat[0])
        n_events = int(rng.poisson(motion.microsaccade_rate_hz * max(total_t, 0.0)))
        if n_events > 0:
            ev_times = np.sort(rng.uniform(t_flat[0], t_flat[-1], size=n_events))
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

    if motion.phase_jitter_std_rad > 0.0:
        jitter_flat = rng.normal(0.0, motion.phase_jitter_std_rad, size=t_flat.shape)
    else:
        jitter_flat = np.zeros_like(t_flat)

    return MotionTrajectory(
        t_s=t_s,
        dx_um=dx_flat.reshape(t_s.shape),
        dy_um=dy_flat.reshape(t_s.shape),
        dz_um=dz_flat.reshape(t_s.shape),
        phase_jitter_rad=jitter_flat.reshape(t_s.shape),
        scan_x_um=x_coords,
        scan_y_um=y_coords,
        bscan_repeat_idx=rep_idx_arr,
        bscan_y_idx=y_idx_arr,
    )
