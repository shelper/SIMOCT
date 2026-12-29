"""High-level OCT simulation orchestration and result data structures."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from octsim.config.schema import ReconConfig, SimulationConfig
from octsim.motion.artifacts import MotionTrajectory
from octsim.motion.pose import PoseFunction
from octsim.motion.truth import phantom_identity, sample_truth
from octsim.phantom.scene import Phantom3D, build_phantom
from octsim.recon.oct import reconstruct_complex_field, reconstruct_oct
from octsim.recon.provider import (
    FlowReconstructionResult,
    ProviderUnavailableError,
    ReconstructionCancelled,
    ReconstructionProvider,
    create_provider,
)


class SimulationCancelled(ReconstructionCancelled):
    """Raised when a running simulation is cancelled by the user."""


@dataclass
class SimulationResult:
    """Complete self-contained simulated dataset (interferogram, OCT, SS/MS, ground truth)."""

    config: SimulationConfig
    interferogram: np.ndarray  # float32 (N_b, N_k, N_x)
    complex_oct: np.ndarray  # complex64 (N_b, N_z, N_x)
    structure_db: np.ndarray  # float32 (N_b, N_z, N_x)
    z_opl_um: np.ndarray  # float64 (N_z,)
    k_rad_um: np.ndarray  # float64 (N_k,)
    lambda_um: np.ndarray  # float64 (N_k,)
    x_um: np.ndarray  # float64 (N_x,)
    y_um: np.ndarray  # float64 (N_b,)
    t_s: np.ndarray  # float64 (N_b, N_x)
    motion_dx_um: np.ndarray  # float64 (N_b, N_x)
    motion_dy_um: np.ndarray  # float64 (N_b, N_x)
    motion_dz_um: np.ndarray  # float64 (N_b, N_x)
    phase_jitter_rad: np.ndarray  # float64 (N_b, N_x)
    gt_tissue_labels: np.ndarray  # uint8   (N_b, N_z, N_x)
    gt_vessel_mask: np.ndarray  # bool    (N_b, N_z, N_x)
    gt_velocity_mm_s: np.ndarray  # float32 (N_b, 3, N_z, N_x)
    gt_speed_mm_s: np.ndarray  # float32 (N_b, N_z, N_x)
    gt_doppler_angle_deg: np.ndarray  # float32 (N_b, N_z, N_x)
    gt_expected_dphi_rad: np.ndarray  # float32 (N_b, N_z, N_x)
    ss_structure_db: np.ndarray | None = None
    ms_structure_db: np.ndarray | None = None
    flow_volume: np.ndarray | None = None
    flow_config: dict | None = None
    flow_method: str = ""
    flow_signed: bool = True
    flow_unit: str = ""
    flow_vmin: float | None = None
    flow_vmax: float | None = None
    flow_provider: str = ""
    elapsed_s: float = 0.0
    trajectory: MotionTrajectory | None = None
    phantom_id: str = ""
    ms_warning: str = ""
    ms_max_displacement_um: float = 0.0
    region_ids: dict[int, int] | None = None
    gt_intrinsic_velocity_mm_s: np.ndarray | None = None
    e_ss: np.ndarray | None = None
    e_ms: np.ndarray | None = None

    def ground_truth_for_bscan(self, idx: int = 0) -> dict[str, np.ndarray]:
        truth = {
            "tissue_labels": self.gt_tissue_labels[idx],
            "vessel_mask": self.gt_vessel_mask[idx],
            "velocity_mm_s": self.gt_velocity_mm_s[idx],
            "speed_mm_s": self.gt_speed_mm_s[idx],
            "doppler_angle_deg": self.gt_doppler_angle_deg[idx],
            "expected_phase_shift_rad": self.gt_expected_dphi_rad[idx],
        }
        if self.gt_intrinsic_velocity_mm_s is not None:
            truth["intrinsic_velocity_mm_s"] = self.gt_intrinsic_velocity_mm_s[idx]
        return truth


def compute_flow_volume(
    complex_oct: np.ndarray,
    recon_cfg: ReconConfig,
    scan_mode: str = "bscan_doppler",
    *,
    n_bscan_repeats: int = 1,
    y_um: np.ndarray | None = None,
    provider: ReconstructionProvider | None = None,
    interferogram: np.ndarray | None = None,
    progress_cb=None,
    cancel_event=None,
) -> FlowReconstructionResult | None:
    """Delegate flow reconstruction of a 3D OCT volume ``(N_b, N_z, N_x)`` to a provider."""
    repeats = int(n_bscan_repeats)
    if scan_mode == "bscan_doppler":
        repeats = 1
    elif scan_mode == "bm_scan_octa":
        repeats = max(2, repeats)
    if y_um is not None:
        positions = np.asarray(y_um)
        if repeats < 1 or positions.shape != (len(complex_oct),) or len(positions) % repeats:
            raise ValueError("Incomplete acquisition groups")
        groups = positions.reshape(-1, repeats)
        if not np.all(groups == groups[:, :1]):
            raise ValueError("All repeats must share the same slow-axis position")
    owns_provider = provider is None
    active = create_provider(recon_cfg) if provider is None else provider
    params = dict(recon_cfg.algorithm_params or {})
    motion = "raw" if recon_cfg.motion_corr == "off" else recon_cfg.motion_corr
    if recon_cfg.flow_method not in {
        "struct",
        "sparse",
        "sparse_vis",
        "sparse_adaptive",
    } and not recon_cfg.flow_method.startswith("bm_"):
        params.setdefault("motion", motion)
    try:
        return active.reconstruct_volume(
            complex_oct,
            algorithm=recon_cfg.flow_method,
            params=params,
            scan_mode=scan_mode,
            n_bscan_repeats=repeats,
            interferogram_3d=interferogram,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
        )
    finally:
        if owns_provider:
            active.close()


def run_simulation(
    config: SimulationConfig,
    phantom: Phantom3D | None = None,
    *,
    pose_fn: PoseFunction | None = None,
    trajectory: MotionTrajectory | None = None,
    provider: ReconstructionProvider | None = None,
    require_provider: bool = False,
    progress_cb=None,
    cancel_event=None,
    bscan_cb=None,
) -> tuple[SimulationResult, Phantom3D]:
    """High-level entry point with true end-to-end progress reporting (0.0 -> 1.0)."""
    t_start = time.perf_counter()

    def _report(frac: float, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(float(min(max(frac, 0.0), 1.0)), msg)

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelled("Simulation cancelled by user.")

    # 0.00 -> 0.10: Build 3D phantom & Mie tables
    if phantom is None:
        _report(0.02, "Building 3D phantom & Mie scattering tables...")
        phantom = build_phantom(config)
    _check_cancel()
    _report(0.10, "Phantom ready — preparing Monte Carlo engine...")

    # 0.10 -> 0.80: Full-wave Monte Carlo simulation across all chunks
    from octsim.engines.monte_carlo import FullWaveMCEngine

    engine = FullWaveMCEngine(config, phantom=phantom, pose_fn=pose_fn, trajectory=trajectory)
    out = engine.run(
        progress_cb=lambda f, msg: _report(0.10 + 0.70 * f, msg),
        cancel_event=cancel_event,
        bscan_cb=bscan_cb,
    )
    _check_cancel()
    ph = engine.phantom

    # 0.80 -> 0.88: OCT FFT reconstruction (+ optional SS/MS decomposition)
    _report(0.81, "Reconstructing complex OCT & structure...")
    complex_oct, structure_db, z_opl_um = reconstruct_oct(out.interferogram, config.source, config.recon)
    ss_db = None
    ms_db = None
    if out.e_ss is not None and out.e_ms is not None:
        _report(0.85, "Reconstructing SS / MS components...")
        ss_cplx, _, _ = reconstruct_complex_field(out.e_ss, config.source, config.recon)
        ms_cplx, _, _ = reconstruct_complex_field(out.e_ms, config.source, config.recon)
        ref_amp = max(float(np.percentile(np.abs(ss_cplx + ms_cplx), 99.8)), 1e-12)
        ss_db = (20.0 * np.log10(np.maximum(np.abs(ss_cplx) / ref_amp, 1e-6))).astype(np.float32)
        ms_db = (20.0 * np.log10(np.maximum(np.abs(ms_cplx) / ref_amp, 1e-6))).astype(np.float32)
    _check_cancel()

    # 0.88 -> 0.93: Extract pixel-aligned 3D ground truth
    n_b, n_z, n_x = complex_oct.shape
    gt_lbl = np.zeros((n_b, n_z, n_x), dtype=np.uint8)
    gt_mask = np.zeros((n_b, n_z, n_x), dtype=np.bool_)
    gt_vel = np.zeros((n_b, 3, n_z, n_x), dtype=np.float32)
    gt_local = np.zeros_like(gt_vel)
    gt_spd = np.zeros((n_b, n_z, n_x), dtype=np.float32)
    gt_ang = np.full((n_b, n_z, n_x), np.nan, dtype=np.float32)
    gt_dphi = np.zeros((n_b, n_z, n_x), dtype=np.float32)

    for b in range(n_b):
        _check_cancel()
        gt_b = sample_truth(ph, out.trajectory, b, z_opl_um, config)
        gt_local[b] = gt_b["intrinsic_velocity_mm_s"]
        gt_lbl[b] = gt_b["tissue_labels"]
        gt_mask[b] = gt_b["vessel_mask"]
        gt_vel[b] = gt_b["velocity_mm_s"]
        gt_spd[b] = gt_b["speed_mm_s"]
        gt_ang[b] = gt_b["doppler_angle_deg"]
        gt_dphi[b] = gt_b["expected_phase_shift_rad"]
        _report(0.88 + 0.05 * ((b + 1) / max(n_b, 1)), f"Extracting 3D ground truth {b + 1}/{n_b}...")

    # 0.93 -> 0.99: Outsource flow reconstruction to configured service provider
    flow_res: FlowReconstructionResult | None = None
    try:
        flow_res = compute_flow_volume(
            complex_oct,
            config.recon,
            config.optics.scan_mode,
            n_bscan_repeats=config.optics.n_bscan_repeats,
            y_um=out.trajectory.scan_y_um,
            provider=provider,
            interferogram=out.interferogram,
            progress_cb=lambda f, msg: _report(0.93 + 0.06 * f, msg),
            cancel_event=cancel_event,
        )
    except ProviderUnavailableError:
        if require_provider:
            raise
        _report(0.99, "Recon provider unavailable — simulation complete (no flow)")

    total_elapsed = time.perf_counter() - t_start
    result = SimulationResult(
        config=config.model_copy(deep=True),
        interferogram=out.interferogram,
        complex_oct=complex_oct,
        structure_db=structure_db,
        z_opl_um=z_opl_um,
        k_rad_um=out.spectrum.k_rad_um,
        lambda_um=out.spectrum.lambda_um,
        x_um=out.trajectory.scan_x_um,
        y_um=out.trajectory.scan_y_um,
        t_s=out.trajectory.t_s,
        motion_dx_um=out.trajectory.dx_um,
        motion_dy_um=out.trajectory.dy_um,
        motion_dz_um=out.trajectory.dz_um,
        phase_jitter_rad=out.trajectory.phase_jitter_rad,
        gt_tissue_labels=gt_lbl,
        gt_vessel_mask=gt_mask,
        gt_velocity_mm_s=gt_vel,
        gt_speed_mm_s=gt_spd,
        gt_doppler_angle_deg=gt_ang,
        gt_expected_dphi_rad=gt_dphi,
        ss_structure_db=ss_db,
        ms_structure_db=ms_db,
        flow_volume=flow_res.values if flow_res is not None else None,
        flow_config=flow_res.config if flow_res else None,
        flow_method=flow_res.algorithm if flow_res is not None else "",
        flow_signed=flow_res.signed if flow_res is not None else True,
        flow_unit=flow_res.unit if flow_res is not None else "",
        flow_vmin=flow_res.suggested_vmin if flow_res is not None else None,
        flow_vmax=flow_res.suggested_vmax if flow_res is not None else None,
        flow_provider=flow_res.provider_id if flow_res is not None else "",
        elapsed_s=total_elapsed,
        trajectory=out.trajectory,
        phantom_id=phantom_identity(ph),
        ms_warning=out.ms_warning,
        ms_max_displacement_um=out.ms_max_displacement_um,
        region_ids=ph.region_ids,
        gt_intrinsic_velocity_mm_s=gt_local,
        e_ss=out.e_ss,
        e_ms=out.e_ms,
    )
    msg_done = (
        f"Complete ({n_b} B-scan(s) in {total_elapsed:.2f} s)"
        if flow_res is not None or config.recon.provider == "none"
        else f"Complete ({n_b} B-scan(s) in {total_elapsed:.2f} s — recon provider offline)"
    )
    _report(1.0, msg_done)
    return result, ph
