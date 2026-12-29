"""Rigid poses in lab axes, translations in µm, scalar-first quaternions."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from octsim.config import MotionArtifactConfig

POSE_HEADER = "t_s,dx_um,dy_um,dz_um,qw,qx,qy,qz"
PoseFunction = Callable[[float], tuple[float, float, float, float, float, float, float]]


def evaluate_pose(
    motion: MotionArtifactConfig, times: np.ndarray, pose_fn: PoseFunction | None, coverage: tuple[float, float]
) -> np.ndarray | None:
    """Return poses in the same shape as times plus one trailing dimension of seven."""
    sources = sum((bool(motion.pose_csv), motion.pose_table is not None, pose_fn is not None))
    if sources == 0:
        return None
    if sources > 1:
        raise ValueError("Choose one pose function, pose_table or pose_csv")
    flat = times.ravel()
    if pose_fn is not None:
        stamps, index = np.unique(flat, return_inverse=True)
        values = np.asarray([pose_fn(float(t)) for t in stamps], dtype=float)
        if values.shape != (len(stamps), 7):
            raise ValueError("A pose function returns dx,dy,dz,qw,qx,qy,qz")
        poses = values[index]
    else:
        if motion.pose_csv:
            with Path(motion.pose_csv).open(encoding="utf-8") as f:
                if f.readline().strip() != POSE_HEADER:
                    raise ValueError(f"Expected pose CSV header {POSE_HEADER}")
                table = np.loadtxt(f, delimiter=",", ndmin=2)
        else:
            table = np.asarray(motion.pose_table, dtype=float)
        if table.ndim != 2 or table.shape[1] != 8 or len(table) < 2 or not np.isfinite(table).all():
            raise ValueError("Supply at least two finite timestamped poses")
        t = table[:, 0]
        if (np.diff(t) <= 0).any():
            raise ValueError("Pose timestamps must be strictly increasing")
        if t[0] > coverage[0] + 1e-12 or t[-1] < coverage[1] - 1e-12:
            raise ValueError("Pose track must cover the complete acquisition")
        _check_quaternions(table[:, 4:])
        rotations = Rotation.from_quat(table[:, [5, 6, 7, 4]])
        q = Slerp(t, rotations)(np.clip(flat, t[0], t[-1])).as_quat()[:, [3, 0, 1, 2]]
        poses = np.column_stack([*(np.interp(flat, t, a) for a in table[:, 1:4].T), q])
    _check_quaternions(poses[:, 3:])
    if not np.isfinite(poses).all() or not np.isfinite(motion.pivot_um).all():
        raise ValueError("Pose values and pivot must be finite")
    return poses.reshape(*times.shape, 7)


def _check_quaternions(q):
    if not np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("Poses require unit quaternions")


def matrices(poses):
    return Rotation.from_quat(poses.reshape(-1, 7)[:, [4, 5, 6, 3]]).as_matrix().reshape(*poses.shape[:-1], 3, 3)


def beam_frames(x, y, poses, pivot):
    """Rows of R are the lab basis vectors in phantom coordinates."""
    basis = matrices(poses)
    lab = np.stack(np.broadcast_arrays(x, y, 0.0), axis=-1)
    origins = pivot + np.einsum("...ji,...j->...i", basis, lab - poses[..., :3] - pivot)
    return np.ascontiguousarray(origins), np.ascontiguousarray(basis)
