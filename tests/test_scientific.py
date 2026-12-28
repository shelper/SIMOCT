from types import SimpleNamespace

import numpy as np
import pytest

from octsim import get_preset, run_simulation
from octsim.phantom.scene import extract_bscan_ground_truth
from octsim.recon import evaluate_flow_metrics
from octsim.recon.metrics import roc_auc_binary
from octsim.simulation import compute_flow_volume


def test_mixed_y_rejected_before_reconstruction():
    cfg = get_preset("bm_scan_octa")
    with pytest.raises(ValueError, match="slow-axis"):
        compute_flow_volume(
            np.ones((4, 16, 128), complex), cfg.recon, cfg.optics.scan_mode, n_bscan_repeats=2, y_um=np.arange(4)
        )


def test_opl_boundaries_motion_and_local_index():
    labels = np.array([1, 201, 2], dtype=np.uint8).reshape(3, 1, 1)
    dn = np.zeros_like(labels, dtype=float)
    dn[1] = 0.1
    phantom = SimpleNamespace(
        labels=labels,
        materials=SimpleNamespace(n_medium=np.full(256, 1.4)),
        velocity_um_s=np.ones((3, 3, 1, 1)) * 1000,
        dn_field=dn,
        voxel_size_um=(10, 10, 10),
        x_min_um=0,
        y_min_um=0,
    )
    z = np.array([-1, 8, 14, 28.5, 29, 43, 70])
    gt = extract_bscan_ground_truth(
        phantom,
        np.array([5, 15, 5]),
        5,
        z,
        2e-5,
        1.3,
        motion_dx_um=np.array([0, 10, 0]),
        motion_dy_um=np.array([0, 0, 10]),
        motion_dz_um=np.array([0, 10, 0]),
    )
    np.testing.assert_array_equal(gt["tissue_labels"][:, 0], [0, 1, 201, 201, 2, 0, 0])
    np.testing.assert_array_equal(gt["tissue_labels"][:, 1], [0, 0, 1, 201, 201, 2, 0])
    assert not gt["tissue_labels"][:, 2].any()
    assert gt["expected_phase_shift_rad"][2, 0] == pytest.approx(-4 * np.pi * 1.5 * 1000 * 2e-5 / 1.3)


def test_phase_units_and_valid_support():
    m = np.ones((2, 10))
    gt = dict(
        vessel_mask=m, tissue_labels=m, velocity_mm_s=np.stack([m] * 3), speed_mm_s=m, expected_phase_shift_rad=0.2 * m
    )
    ramp = 0.8 * m
    ramp[:, -4:] = np.nan
    assert np.isnan(evaluate_flow_metrics(ramp, gt, unit="PIM")["phase_mae_rad"])
    for unit, factor in [("rad / lag", 1), ("rad / step", 4), ("rad / B-scan", 1)]:
        scores = evaluate_flow_metrics(ramp / factor, gt, unit=unit, lag=4, repeat_interval_lines=4)
        assert scores["phase_mae_rad"] < 1e-10
        assert scores["vessel_pixels"] == 12
    assert roc_auc_binary([0, 0], [True, False]) == 0.5


def test_ri_fluctuation_reaches_detector():
    cfg = get_preset("doppler_tilted_vessels")
    cfg.optics.n_y = 1
    cfg.optics.n_alines = 32
    cfg.source.n_k = 128
    cfg.source.snr_db = 120
    cfg.engine.n_photons_per_aline = 32
    cfg.engine.max_scattering_order = 4
    cfg.recon.provider = "none"
    cfg.tissue.ri_fluctuation_std = 0.004
    first, _ = run_simulation(cfg)
    cfg.tissue.ri_fluctuation_std = 0.012
    second, _ = run_simulation(cfg)
    assert first.config.tissue.ri_fluctuation_std == 0.004
    assert not np.allclose(first.interferogram, second.interferogram, atol=0)
    assert get_preset("bm_scan_octa").recon.flow_method == "bm_amp_decorr"
