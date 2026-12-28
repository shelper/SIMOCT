"""Quantitative validation metrics comparing reconstructed flow maps against 3D ground truth."""

from __future__ import annotations

import numpy as np


def roc_auc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC AUC with tie handling (no scikit-learn dependency)."""
    from scipy.stats import rankdata

    y = np.asarray(labels, dtype=bool).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    valid = np.isfinite(s)
    y = y[valid]
    s = s[valid]
    n_pos = int(np.sum(y))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    u = float(np.sum(ranks[y]) - n_pos * (n_pos + 1) / 2.0)
    return u / float(n_pos * n_neg)


def evaluate_flow_metrics(
    estimated_flow: np.ndarray,
    gt: dict[str, np.ndarray],
    signed: bool = True,
    *,
    unit: str = "",
    lag: int = 1,
    repeat_interval_lines: float | None = None,
) -> dict[str, float]:
    """Evaluate flow estimator against pixel-aligned ground truth."""
    est = np.asarray(estimated_flow, dtype=np.float64)
    vessel = np.asarray(gt["vessel_mask"], dtype=bool)
    static_tissue = (np.asarray(gt["tissue_labels"]) > 0) & (~vessel)
    vz = np.asarray(gt["velocity_mm_s"][2], dtype=np.float64)
    speed = np.asarray(gt["speed_mm_s"], dtype=np.float64)
    exp_dphi = np.asarray(gt["expected_phase_shift_rad"], dtype=np.float64)

    if est.shape != vessel.shape or lag < 1:
        raise ValueError("Require a matching reference grid and positive lag")
    valid = np.isfinite(est)
    vessel = vessel & valid
    static_tissue &= valid
    mag_score = np.abs(est) if signed else est
    eval_mask = vessel | static_tissue
    auc = roc_auc_binary(mag_score[eval_mask], vessel[eval_mask])

    v_vals = mag_score[vessel]
    bg_vals = mag_score[static_tissue]
    if v_vals.size > 0 and bg_vals.size > 0:
        cnr = float(
            (np.mean(v_vals) - np.mean(bg_vals))
            / max(np.sqrt(0.5 * (np.var(v_vals) + np.var(bg_vals))), 1e-12)
        )
    else:
        cnr = float("nan")

    if v_vals.size >= 5 and np.ptp(speed[vessel]) and np.ptp(v_vals):
        from scipy.stats import spearmanr

        rho_speed = float(spearmanr(mag_score[vessel], speed[vessel]).statistic)
    else:
        rho_speed = float("nan")

    sign_acc = float("nan")
    phase_mae = float("nan")
    if signed and np.any(vessel):
        # Ground truth is per adjacent A-line. Wrapped phase divided by
        # lag has a smaller period, so restore the full phase before wrapping.
        phase = unit in {"rad / lag", "rad / step", "rad / line", "rad / B-scan"}
        divisor = lag if unit == "rad / step" else 1
        if unit == "rad / B-scan":
            if repeat_interval_lines is None or repeat_interval_lines <= 0:
                raise ValueError("BM Doppler requires the measured repeat interval in A-line periods")
            exp_dphi = exp_dphi * repeat_interval_lines
        elif unit in {"rad / lag", "rad / step"}:
            exp_dphi = exp_dphi * lag
        strong = vessel & (np.abs(exp_dphi) > 0.05) & (np.abs(exp_dphi) < 2.8)
        if np.sum(strong) >= 5:
            sign_acc = float(np.mean(np.sign(est[strong]) == np.sign(exp_dphi[strong])))
        if phase:
            known = vessel & np.isfinite(exp_dphi)
            if known.any():
                diff = np.angle(np.exp(1j * (est[known] * divisor - exp_dphi[known])))
                phase_mae = float(np.mean(np.abs(diff))) / divisor

    return {
        "roc_auc": auc,
        "cnr": cnr,
        "spearman_speed": rho_speed,
        "sign_accuracy": sign_acc,
        "phase_mae_rad": phase_mae,
        "vessel_pixels": float(np.sum(vessel)),
        "mean_abs_vz_mm_s": float(np.mean(np.abs(vz[vessel]))) if np.any(vessel) else 0.0,
    }


def binned_velocity_curve(
    estimated_flow: np.ndarray,
    gt_velocity: np.ndarray,
    vessel_mask: np.ndarray,
    n_bins: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute binned (centers, means, stds) curve for Q-OCTA / Doppler calibration plots."""
    mask = np.asarray(vessel_mask, dtype=bool)
    x = np.asarray(gt_velocity, dtype=np.float64)[mask]
    y = np.asarray(estimated_flow, dtype=np.float64)[mask]
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 4:
        return np.zeros(0), np.zeros(0), np.zeros(0)

    edges = np.linspace(float(np.min(x)), float(np.max(x)), n_bins + 1)
    centers, means, stds = [], [], []
    for i in range(n_bins):
        sel = (x >= edges[i]) & (x < edges[i + 1] if i < n_bins - 1 else x <= edges[i + 1])
        if np.sum(sel) >= 2:
            centers.append(0.5 * (edges[i] + edges[i + 1]))
            means.append(float(np.mean(y[sel])))
            stds.append(float(np.std(y[sel])))
    return np.asarray(centers), np.asarray(means), np.asarray(stds)
