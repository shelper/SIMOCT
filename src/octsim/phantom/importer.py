"""Importers for vascular centerline trees (.swc, .json) and labeled 3D volumes (.npy, .npz, .h5, .tif, .nii)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from octsim.config.schema import ExternalModelConfig
from octsim.phantom.tissue import BG_LABEL, BLOOD_LABEL, WALL_LABEL
from octsim.phantom.vessels import VesselSegment


def load_centerline_swc(
    path: str | Path,
    *,
    scale_um: float = 1.0,
    default_peak_velocity_mm_s: float = 4.0,
    wall_ratio: float = 0.15,
    profile_power: float = 2.0,
) -> list[VesselSegment]:
    """Load a vascular centerline tree in standard SWC format: `id type x y z radius parent`."""
    nodes: dict[int, tuple[np.ndarray, float, int]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        nid = int(parts[0])
        x, y, z, r = (float(parts[2]) * scale_um, float(parts[3]) * scale_um, float(parts[4]) * scale_um, float(parts[5]) * scale_um)
        parent = int(parts[6])
        nodes[nid] = (np.array([x, y, z], dtype=np.float64), max(r, 1.0), parent)

    if not nodes:
        return []

    # Scale flow velocity with radius relative to root/max radius (Murray's law: v ~ R)
    max_r = max(r for _, r, _ in nodes.values())
    segments: list[VesselSegment] = []
    for pos, r, parent in nodes.values():
        if parent == -1 or parent not in nodes:
            continue
        p_pos, p_r, _ = nodes[parent]
        if np.linalg.norm(pos - p_pos) < 1e-6:
            continue
        r_seg = 0.5 * (r + p_r)
        v_peak_um_s = default_peak_velocity_mm_s * 1e3 * (r_seg / max(max_r, 1e-6))
        segments.append(
            VesselSegment(
                p0_um=p_pos.copy(),
                p1_um=pos.copy(),
                radius_um=r_seg,
                wall_um=r_seg * wall_ratio,
                v_peak_um_s=v_peak_um_s,
                profile_power=profile_power,
            )
        )
    return segments


def load_centerline_json(
    path: str | Path,
    *,
    scale_um: float = 1.0,
    default_peak_velocity_mm_s: float = 4.0,
    wall_ratio: float = 0.15,
    profile_power: float = 2.0,
) -> list[VesselSegment]:
    """Load a vascular centerline tree from JSON.

    Supported schemas:
      - {"nodes": [{"id": 1, "x": .., "y": .., "z": .., "r": .., "parent": -1, "v_mm_s": optional}]}
      - {"segments": [{"p0": [x,y,z], "p1": [x,y,z], "radius": r, "v_mm_s": optional}]}
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    segments: list[VesselSegment] = []

    if "segments" in data:
        for s in data["segments"]:
            r = float(s.get("radius", s.get("r", 20.0))) * scale_um
            v_mm_s = float(s.get("v_mm_s", default_peak_velocity_mm_s))
            segments.append(
                VesselSegment(
                    p0_um=np.array(s["p0"], dtype=np.float64) * scale_um,
                    p1_um=np.array(s["p1"], dtype=np.float64) * scale_um,
                    radius_um=r,
                    wall_um=float(s.get("wall", r * wall_ratio)),
                    v_peak_um_s=v_mm_s * 1e3,
                    profile_power=float(s.get("profile_power", profile_power)),
                )
            )
        return segments

    nodes_raw = data.get("nodes", [])
    nodes: dict[int, tuple[np.ndarray, float, int, float | None]] = {}
    for nd in nodes_raw:
        nid = int(nd["id"])
        pos = np.array([nd["x"], nd["y"], nd["z"]], dtype=np.float64) * scale_um
        r = float(nd.get("r", nd.get("radius", 15.0))) * scale_um
        parent = int(nd.get("parent", -1))
        v_opt = float(nd["v_mm_s"]) if "v_mm_s" in nd else None
        nodes[nid] = (pos, max(r, 1.0), parent, v_opt)

    if not nodes:
        return []
    max_r = max(r for _, r, _, _ in nodes.values())
    for pos, r, parent, v_opt in nodes.values():
        if parent == -1 or parent not in nodes:
            continue
        p_pos, p_r, _, _ = nodes[parent]
        if np.linalg.norm(pos - p_pos) < 1e-6:
            continue
        r_seg = 0.5 * (r + p_r)
        v_mm_s = v_opt if v_opt is not None else default_peak_velocity_mm_s * (r_seg / max(max_r, 1e-6))
        segments.append(
            VesselSegment(
                p0_um=p_pos.copy(),
                p1_um=pos.copy(),
                radius_um=r_seg,
                wall_um=r_seg * wall_ratio,
                v_peak_um_s=v_mm_s * 1e3,
                profile_power=profile_power,
            )
        )
    return segments


def _load_array(path: Path, preferred: str = "labels") -> np.ndarray:
    suffix = "".join(path.suffixes).lower()
    if suffix.endswith(".npy"):
        return np.load(path)
    if suffix.endswith(".npz"):
        data = np.load(path)
        key = preferred if preferred in data else ("velocity" if "velocity" in data else data.files[0])
        return data[key]
    if suffix.endswith(".h5") or suffix.endswith(".hdf5"):
        import h5py

        with h5py.File(path, "r") as f:
            for key in (preferred, "labels", "volume", "velocity", "gt/tissue_labels"):
                if key in f:
                    return np.asarray(f[key])
            first_key = next(iter(f.keys()))
            return np.asarray(f[first_key])
    if suffix.endswith(".tif") or suffix.endswith(".tiff"):
        try:
            import tifffile
        except ImportError as exc:
            raise ImportError("Install optional dependency `octsim[io]` for TIFF import.") from exc
        return tifffile.imread(path)
    if suffix.endswith(".nii") or suffix.endswith(".nii.gz"):
        try:
            import nibabel as nib
        except ImportError as exc:
            raise ImportError("Install optional dependency `octsim[io]` for NIfTI import.") from exc
        return np.asarray(nib.load(str(path)).dataobj)
    raise ValueError(f"Unsupported 3D volume format: {path}")


def load_labeled_volume(
    cfg: ExternalModelConfig,
    n_layers: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Load an external 3D labeled tissue volume (Nz, Ny, Nx) and optional velocity (3, Nz, Ny, Nx)."""
    raw = _load_array(Path(cfg.path))
    if raw.ndim != 3:
        raise ValueError(f"Expected 3D labeled volume (Nz, Ny, Nx), got shape {raw.shape}")

    raw_int = np.asarray(raw, dtype=np.int32)
    labels = np.zeros(raw_int.shape, dtype=np.uint8)
    labels[raw_int == cfg.wall_label] = WALL_LABEL
    labels[raw_int == cfg.blood_label] = BLOOD_LABEL
    tissue_mask = (raw_int != 0) & (raw_int != cfg.wall_label) & (raw_int != cfg.blood_label)
    if np.any(tissue_mask):
        # Remap arbitrary tissue IDs into valid layer range 1..max(1, n_layers)
        labels[tissue_mask] = np.clip(raw_int[tissue_mask], 1, max(1, n_layers)).astype(np.uint8)
    labels[raw_int == 0] = BG_LABEL

    vel = None
    if cfg.velocity_path:
        v_raw = np.asarray(_load_array(Path(cfg.velocity_path), "velocity"), dtype=np.float32)
        if v_raw.shape != (3, *labels.shape):
            raise ValueError(
                f"Velocity field shape {v_raw.shape} does not match (3, *labels.shape)={(3, *labels.shape)}"
            )
        # Convention: velocity files store mm/s -> convert to um/s
        vel = v_raw * 1e3
    return labels, vel
