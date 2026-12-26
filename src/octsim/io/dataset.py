"""Self-describing HDF5 and NPZ dataset I/O for simulated 2D/3D OCT datasets + ground truth."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from octsim.config.schema import ReconConfig, SimulationConfig
from octsim.engines.monte_carlo import EngineOutput, FullWaveMCEngine
from octsim.phantom.scene import Phantom3D, build_phantom, extract_bscan_ground_truth
from octsim.recon.flow import compute_flow_preview
from octsim.recon.oct import reconstruct_complex_field, reconstruct_oct


class SimulationCancelled(RuntimeError):
    """Raised when a running simulation is cancelled by the user."""


@dataclass
class SimulationResult:
    """Complete self-contained simulated dataset (interferogram, OCT, SS/MS, ground truth)."""

    config: SimulationConfig
    interferogram: np.ndarray        # float32 (N_b, N_k, N_x)
    complex_oct: np.ndarray          # complex64 (N_b, N_z, N_x)
    structure_db: np.ndarray         # float32 (N_b, N_z, N_x)
    z_opl_um: np.ndarray             # float64 (N_z,)
    k_rad_um: np.ndarray             # float64 (N_k,)
    lambda_um: np.ndarray            # float64 (N_k,)
    x_um: np.ndarray                 # float64 (N_x,)
    y_um: np.ndarray                 # float64 (N_b,)
    t_s: np.ndarray                  # float64 (N_b, N_x)
    motion_dx_um: np.ndarray         # float64 (N_b, N_x)
    motion_dy_um: np.ndarray         # float64 (N_b, N_x)
    motion_dz_um: np.ndarray         # float64 (N_b, N_x)
    phase_jitter_rad: np.ndarray     # float64 (N_b, N_x)
    gt_tissue_labels: np.ndarray     # uint8   (N_b, N_z, N_x)
    gt_vessel_mask: np.ndarray       # bool    (N_b, N_z, N_x)
    gt_velocity_mm_s: np.ndarray     # float32 (N_b, 3, N_z, N_x)
    gt_speed_mm_s: np.ndarray        # float32 (N_b, N_z, N_x)
    gt_doppler_angle_deg: np.ndarray # float32 (N_b, N_z, N_x)
    gt_expected_dphi_rad: np.ndarray # float32 (N_b, N_z, N_x)
    ss_structure_db: np.ndarray | None = None
    ms_structure_db: np.ndarray | None = None
    flow_volume: np.ndarray | None = None
    flow_method: str = ""
    elapsed_s: float = 0.0

    def ground_truth_for_bscan(self, idx: int = 0) -> dict[str, np.ndarray]:
        return {
            "tissue_labels": self.gt_tissue_labels[idx],
            "vessel_mask": self.gt_vessel_mask[idx],
            "velocity_mm_s": self.gt_velocity_mm_s[idx],
            "speed_mm_s": self.gt_speed_mm_s[idx],
            "doppler_angle_deg": self.gt_doppler_angle_deg[idx],
            "expected_phase_shift_rad": self.gt_expected_dphi_rad[idx],
        }


def compute_flow_volume(
    complex_oct: np.ndarray,
    recon_cfg: ReconConfig,
    scan_mode: str = "bscan_doppler",
    *,
    progress_cb=None,
    cancel_event=None,
) -> np.ndarray:
    """Compute a 3D flow volume (N_b, N_z, N_x) off the GUI thread with progress reporting."""
    n_b, n_z, n_x = complex_oct.shape
    if recon_cfg.flow_method == "octa" and scan_mode == "bm_scan_octa" and n_b >= 2:
        if progress_cb:
            progress_cb(0.2, "Computing multi-B-scan OCTA decorrelation...")
        octa_2d = compute_flow_preview(complex_oct, recon_cfg).astype(np.float32, copy=False)
        if progress_cb:
            progress_cb(1.0, "OCTA decorrelation complete")
        return np.broadcast_to(octa_2d[None, :, :], (n_b, n_z, n_x)).copy()

    out = np.empty((n_b, n_z, n_x), dtype=np.float32)
    for b in range(n_b):
        if cancel_event is not None and cancel_event.is_set():
            raise SimulationCancelled("Flow computation cancelled.")
        out[b] = compute_flow_preview(complex_oct[b], recon_cfg)
        if progress_cb:
            progress_cb(
                (b + 1) / max(n_b, 1),
                f"Computing {recon_cfg.flow_method.upper()} flow B-scan {b + 1}/{n_b}...",
            )
    return out


def run_simulation(
    config: SimulationConfig,
    phantom: Phantom3D | None = None,
    *,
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
    engine = FullWaveMCEngine(config, phantom=phantom)
    out: EngineOutput = engine.run(
        progress_cb=lambda f, msg: _report(0.10 + 0.70 * f, msg),
        cancel_event=cancel_event,
        bscan_cb=bscan_cb,
    )
    _check_cancel()
    ph = engine.phantom

    # 0.80 -> 0.88: OCT reconstruction (+ optional SS/MS decomposition)
    _report(0.81, "Reconstructing complex OCT & structure...")
    complex_oct, structure_db, z_opl_um = reconstruct_oct(
        out.interferogram, config.source, config.recon
    )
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
    gt_spd = np.zeros((n_b, n_z, n_x), dtype=np.float32)
    gt_ang = np.full((n_b, n_z, n_x), np.nan, dtype=np.float32)
    gt_dphi = np.zeros((n_b, n_z, n_x), dtype=np.float32)

    n_ref = float(config.tissue.layers[0].n_medium) if config.tissue.layers else config.tissue.n_background
    for b in range(n_b):
        _check_cancel()
        gt_b = extract_bscan_ground_truth(
            ph,
            out.trajectory.scan_x_um,
            float(out.trajectory.scan_y_um[b]),
            z_opl_um,
            config.optics.dt_aline_s,
            config.source.center_wavelength_um,
            n_ref=n_ref,
        )
        gt_lbl[b] = gt_b["tissue_labels"]
        gt_mask[b] = gt_b["vessel_mask"]
        gt_vel[b] = gt_b["velocity_mm_s"]
        gt_spd[b] = gt_b["speed_mm_s"]
        gt_ang[b] = gt_b["doppler_angle_deg"]
        gt_dphi[b] = gt_b["expected_phase_shift_rad"]
        _report(0.88 + 0.05 * ((b + 1) / max(n_b, 1)), f"Extracting 3D ground truth {b + 1}/{n_b}...")

    # 0.93 -> 0.99: Precompute Doppler / PIM flow volume off the GUI thread
    flow_vol = compute_flow_volume(
        complex_oct,
        config.recon,
        config.optics.scan_mode,
        progress_cb=lambda f, msg: _report(0.93 + 0.06 * f, msg),
        cancel_event=cancel_event,
    )

    total_elapsed = time.perf_counter() - t_start
    result = SimulationResult(
        config=config,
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
        flow_volume=flow_vol,
        flow_method=config.recon.flow_method,
        elapsed_s=total_elapsed,
    )
    _report(1.0, f"Complete ({n_b} B-scan(s) in {total_elapsed:.2f} s)")
    return result, ph


def save_dataset_h5(result: SimulationResult, path: str | Path) -> Path:
    """Save complete self-describing HDF5 dataset (standard layout readable by any tool)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        f.attrs["format"] = "octsim-v1"
        f.attrs["config_json"] = result.config.to_json()
        f.attrs["elapsed_s"] = result.elapsed_s
        f.attrs["center_wavelength_nm"] = result.config.source.center_wavelength_nm
        f.attrs["bandwidth_fwhm_nm"] = result.config.source.bandwidth_fwhm_nm
        f.attrs["scan_rate_hz"] = result.config.optics.scan_rate_hz
        f.attrs["oversampling_ratio"] = result.config.optics.effective_oversampling

        f.create_dataset("interferogram", data=result.interferogram, compression="gzip", compression_opts=3)
        f.create_dataset("complex_oct", data=result.complex_oct, compression="gzip", compression_opts=3)
        f.create_dataset("structure_db", data=result.structure_db, compression="gzip", compression_opts=3)
        if result.ss_structure_db is not None:
            f.create_dataset("ss_structure_db", data=result.ss_structure_db, compression="gzip", compression_opts=3)
        if result.ms_structure_db is not None:
            f.create_dataset("ms_structure_db", data=result.ms_structure_db, compression="gzip", compression_opts=3)

        ax = f.create_group("axes")
        ax.create_dataset("z_opl_um", data=result.z_opl_um)
        ax.create_dataset("k_rad_um", data=result.k_rad_um)
        ax.create_dataset("lambda_um", data=result.lambda_um)
        ax.create_dataset("x_um", data=result.x_um)
        ax.create_dataset("y_um", data=result.y_um)
        ax.create_dataset("t_s", data=result.t_s)

        gt = f.create_group("gt")
        gt.create_dataset("tissue_labels", data=result.gt_tissue_labels, compression="gzip")
        gt.create_dataset("vessel_mask", data=result.gt_vessel_mask, compression="gzip")
        gt.create_dataset("velocity_mm_s", data=result.gt_velocity_mm_s, compression="gzip")
        gt.create_dataset("speed_mm_s", data=result.gt_speed_mm_s, compression="gzip")
        gt.create_dataset("doppler_angle_deg", data=result.gt_doppler_angle_deg, compression="gzip")
        gt.create_dataset("expected_dphi_rad", data=result.gt_expected_dphi_rad, compression="gzip")
        gt.create_dataset("motion_dx_um", data=result.motion_dx_um)
        gt.create_dataset("motion_dy_um", data=result.motion_dy_um)
        gt.create_dataset("motion_dz_um", data=result.motion_dz_um)
        gt.create_dataset("phase_jitter_rad", data=result.phase_jitter_rad)

        # Reuse precomputed flow_volume if available
        flow_prev = (
            result.flow_volume
            if result.flow_volume is not None
            else compute_flow_volume(result.complex_oct, result.config.recon, result.config.optics.scan_mode)
        )
        f.create_dataset("flow_preview", data=flow_prev, compression="gzip", compression_opts=3)
    return out


def load_dataset_h5(path: str | Path) -> SimulationResult:
    """Load an octsim HDF5 dataset back into a SimulationResult."""
    with h5py.File(path, "r") as f:
        cfg = SimulationConfig.from_json(f.attrs["config_json"])
        ss = np.asarray(f["ss_structure_db"]) if "ss_structure_db" in f else None
        ms = np.asarray(f["ms_structure_db"]) if "ms_structure_db" in f else None
        fv = np.asarray(f["flow_preview"]) if "flow_preview" in f else None
        return SimulationResult(
            config=cfg,
            interferogram=np.asarray(f["interferogram"]),
            complex_oct=np.asarray(f["complex_oct"]),
            structure_db=np.asarray(f["structure_db"]),
            z_opl_um=np.asarray(f["axes/z_opl_um"]),
            k_rad_um=np.asarray(f["axes/k_rad_um"]),
            lambda_um=np.asarray(f["axes/lambda_um"]),
            x_um=np.asarray(f["axes/x_um"]),
            y_um=np.asarray(f["axes/y_um"]),
            t_s=np.asarray(f["axes/t_s"]),
            motion_dx_um=np.asarray(f["gt/motion_dx_um"]),
            motion_dy_um=np.asarray(f["gt/motion_dy_um"]),
            motion_dz_um=np.asarray(f["gt/motion_dz_um"]),
            phase_jitter_rad=np.asarray(f["gt/phase_jitter_rad"]),
            gt_tissue_labels=np.asarray(f["gt/tissue_labels"]),
            gt_vessel_mask=np.asarray(f["gt/vessel_mask"]),
            gt_velocity_mm_s=np.asarray(f["gt/velocity_mm_s"]),
            gt_speed_mm_s=np.asarray(f["gt/speed_mm_s"]),
            gt_doppler_angle_deg=np.asarray(f["gt/doppler_angle_deg"]),
            gt_expected_dphi_rad=np.asarray(f["gt/expected_dphi_rad"]),
            ss_structure_db=ss,
            ms_structure_db=ms,
            flow_volume=fv,
            flow_method=cfg.recon.flow_method if fv is not None else "",
            elapsed_s=float(f.attrs.get("elapsed_s", 0.0)),
        )


def save_dataset_npz(result: SimulationResult, path: str | Path) -> Path:
    """Save dataset as compressed NumPy .npz archive."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        config_json=result.config.to_json(),
        interferogram=result.interferogram,
        complex_oct=result.complex_oct,
        structure_db=result.structure_db,
        z_opl_um=result.z_opl_um,
        k_rad_um=result.k_rad_um,
        lambda_um=result.lambda_um,
        x_um=result.x_um,
        y_um=result.y_um,
        t_s=result.t_s,
        gt_tissue_labels=result.gt_tissue_labels,
        gt_vessel_mask=result.gt_vessel_mask,
        gt_velocity_mm_s=result.gt_velocity_mm_s,
        gt_speed_mm_s=result.gt_speed_mm_s,
        gt_doppler_angle_deg=result.gt_doppler_angle_deg,
        gt_expected_dphi_rad=result.gt_expected_dphi_rad,
        motion_dx_um=result.motion_dx_um,
        motion_dy_um=result.motion_dy_um,
        motion_dz_um=result.motion_dz_um,
        phase_jitter_rad=result.phase_jitter_rad,
    )
    return out
