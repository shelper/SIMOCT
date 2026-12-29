"""Self-describing HDF5 and NPZ dataset serialization for simulated 2D/3D OCT datasets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from octsim.config.schema import SimulationConfig
from octsim.motion.artifacts import MotionTrajectory
from octsim.simulation import (
    SimulationCancelled,
    SimulationResult,
    compute_flow_volume,
    run_simulation,
)

__all__ = [
    "SimulationCancelled",
    "SimulationResult",
    "compute_flow_volume",
    "load_dataset_h5",
    "run_simulation",
    "save_dataset_h5",
    "save_dataset_npz",
]


def save_dataset_h5(result: SimulationResult, path: str | Path) -> Path:
    """Save complete self-describing HDF5 dataset (standard layout readable by any tool)."""
    import h5py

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

        f.attrs["phantom_id"] = result.phantom_id
        f.attrs["ms_warning"] = result.ms_warning
        f.attrs["ms_max_displacement_um"] = result.ms_max_displacement_um
        f.attrs["region_ids"] = json.dumps(result.region_ids)
        if result.trajectory is not None:
            acquisition = f.create_group("acquisition")
            for key, data in vars(result.trajectory).items():
                acquisition.create_dataset(key, data=data, compression="gzip" if np.ndim(data) else None)
        for name, data in (
            ("gt/intrinsic_velocity_mm_s", result.gt_intrinsic_velocity_mm_s),
            ("e_ss", result.e_ss),
            ("e_ms", result.e_ms),
        ):
            if data is not None:
                f.create_dataset(name, data=data, compression="gzip")
        # Save flow_preview only if already computed (never block file save on a remote service)
        if result.flow_volume is not None:
            ds = f.create_dataset("flow_preview", data=result.flow_volume, compression="gzip", compression_opts=3)
            f.create_dataset("flow_config_json", data=json.dumps(result.flow_config))
            ds.attrs["flow_method"] = result.flow_method
            ds.attrs["flow_signed"] = bool(result.flow_signed)
            ds.attrs["flow_unit"] = result.flow_unit
            ds.attrs["flow_provider"] = result.flow_provider
            if result.flow_vmin is not None:
                ds.attrs["flow_vmin"] = float(result.flow_vmin)
            if result.flow_vmax is not None:
                ds.attrs["flow_vmax"] = float(result.flow_vmax)
    return out


def load_dataset_h5(path: str | Path) -> SimulationResult:
    """Load an octsim HDF5 dataset back into a SimulationResult."""
    import h5py

    with h5py.File(path, "r") as f:
        cfg = SimulationConfig.from_json(f.attrs["config_json"])
        ss = np.asarray(f["ss_structure_db"]) if "ss_structure_db" in f else None
        ms = np.asarray(f["ms_structure_db"]) if "ms_structure_db" in f else None
        fv = None
        flow_method = ""
        flow_signed = True
        flow_unit = ""
        flow_vmin = None
        flow_vmax = None
        flow_provider = ""
        if "flow_preview" in f:
            ds = f["flow_preview"]
            fv = np.asarray(ds)
            flow_method = str(ds.attrs.get("flow_method", cfg.recon.flow_method))
            flow_signed = bool(ds.attrs.get("flow_signed", True))
            flow_unit = str(ds.attrs.get("flow_unit", ""))
            flow_provider = str(ds.attrs.get("flow_provider", ""))
            if "flow_vmin" in ds.attrs:
                flow_vmin = float(ds.attrs["flow_vmin"])
            if "flow_vmax" in ds.attrs:
                flow_vmax = float(ds.attrs["flow_vmax"])
        trajectory = (
            MotionTrajectory(**{k: np.asarray(v) for k, v in f["acquisition"].items()}) if "acquisition" in f else None
        )
        regions = json.loads(f.attrs.get("region_ids", "null"))
        return SimulationResult(
            ms_warning=str(f.attrs.get("ms_warning", "")),
            ms_max_displacement_um=float(f.attrs.get("ms_max_displacement_um", 0.0)),
            trajectory=trajectory,
            phantom_id=str(f.attrs.get("phantom_id", "")),
            region_ids={int(k): v for k, v in regions.items()} if regions is not None else None,
            gt_intrinsic_velocity_mm_s=np.asarray(f["gt/intrinsic_velocity_mm_s"])
            if "gt/intrinsic_velocity_mm_s" in f
            else None,
            e_ss=np.asarray(f["e_ss"]) if "e_ss" in f else None,
            e_ms=np.asarray(f["e_ms"]) if "e_ms" in f else None,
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
            flow_config=json.loads(f["flow_config_json"][()]) if "flow_config_json" in f else None,
            flow_method=flow_method,
            flow_signed=flow_signed,
            flow_unit=flow_unit,
            flow_vmin=flow_vmin,
            flow_vmax=flow_vmax,
            flow_provider=flow_provider,
            elapsed_s=float(f.attrs.get("elapsed_s", 0.0)),
        )


def save_dataset_npz(result: SimulationResult, path: str | Path) -> Path:
    """Save dataset as compressed NumPy .npz archive (including optional SS/MS and flow fields)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, object] = {
        "config_json": result.config.to_json(),
        "interferogram": result.interferogram,
        "complex_oct": result.complex_oct,
        "structure_db": result.structure_db,
        "z_opl_um": result.z_opl_um,
        "k_rad_um": result.k_rad_um,
        "lambda_um": result.lambda_um,
        "x_um": result.x_um,
        "y_um": result.y_um,
        "t_s": result.t_s,
        "gt_tissue_labels": result.gt_tissue_labels,
        "gt_vessel_mask": result.gt_vessel_mask,
        "gt_velocity_mm_s": result.gt_velocity_mm_s,
        "gt_speed_mm_s": result.gt_speed_mm_s,
        "gt_doppler_angle_deg": result.gt_doppler_angle_deg,
        "gt_expected_dphi_rad": result.gt_expected_dphi_rad,
        "motion_dx_um": result.motion_dx_um,
        "motion_dy_um": result.motion_dy_um,
        "motion_dz_um": result.motion_dz_um,
        "phase_jitter_rad": result.phase_jitter_rad,
    }
    arrays["phantom_id"] = result.phantom_id
    arrays["ms_warning"] = result.ms_warning
    arrays["ms_max_displacement_um"] = result.ms_max_displacement_um
    arrays["region_ids"] = json.dumps(result.region_ids)
    if result.trajectory is not None:
        arrays.update({f"acquisition_{k}": v for k, v in vars(result.trajectory).items()})
    for name in ("gt_intrinsic_velocity_mm_s", "e_ss", "e_ms"):
        if getattr(result, name) is not None:
            arrays[name] = getattr(result, name)
    if result.ss_structure_db is not None:
        arrays["ss_structure_db"] = result.ss_structure_db
    if result.ms_structure_db is not None:
        arrays["ms_structure_db"] = result.ms_structure_db
    if result.flow_volume is not None:
        arrays["flow_preview"] = result.flow_volume
        arrays["flow_config_json"] = json.dumps(result.flow_config)
        arrays["flow_method"] = result.flow_method
        arrays["flow_signed"] = np.bool_(result.flow_signed)
        arrays["flow_unit"] = result.flow_unit
        arrays["flow_provider"] = result.flow_provider
        if result.flow_vmin is not None:
            arrays["flow_vmin"] = np.float64(result.flow_vmin)
        if result.flow_vmax is not None:
            arrays["flow_vmax"] = np.float64(result.flow_vmax)
    np.savez_compressed(out, **arrays)
    return out
