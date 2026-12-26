"""Tests for PIM/DLS-PIM/PSM/OCTA flow estimators and HDF5/NPZ 3D dataset round-trip."""

from __future__ import annotations

import numpy as np

from octsim.config import get_preset
from octsim.io import load_dataset_h5, run_simulation, save_dataset_h5, save_dataset_npz
from octsim.recon import (
    compute_dls_pim_flow,
    compute_octa_decorrelation,
    compute_pim_flow,
    compute_psm_flow,
    evaluate_flow_metrics,
)


def test_flow_estimators_detect_tilted_vessels():
    cfg = get_preset("doppler_tilted_vessels")
    cfg.engine.max_scattering_order = 1
    cfg.engine.include_fresnel_interfaces = False
    cfg.source.snr_db = 45.0
    res, _ = run_simulation(cfg)
    gt = res.ground_truth_for_bscan(0)
    c = res.complex_oct[0]

    psm = compute_psm_flow(c, 2.0, 5.0, 1)
    pim = compute_pim_flow(c, 2.0, 5.0, 1.0, 1)
    dls = compute_dls_pim_flow(c, 2.0, 5.0, 1.0)["flow"]

    assert evaluate_flow_metrics(psm, gt, signed=True)["roc_auc"] > 0.82
    assert evaluate_flow_metrics(pim, gt, signed=True)["roc_auc"] > 0.78
    assert evaluate_flow_metrics(dls, gt, signed=True)["roc_auc"] > 0.85
    assert evaluate_flow_metrics(pim, gt, signed=True)["sign_accuracy"] > 0.90


def test_bm_scan_octa_and_3d_h5_npz_roundtrip(tmp_path):
    cfg = get_preset("vascular_tree_3d_cscan")
    cfg.optics.n_alines = 48
    cfg.optics.n_y = 4
    cfg.source.n_k = 128
    cfg.engine.n_photons_per_aline = 64
    cfg.engine.max_scattering_order = 2
    cfg.engine.separate_ss_ms = True

    res, _ = run_simulation(cfg)
    assert res.interferogram.shape == (4, 128, 48)
    assert res.complex_oct.shape == (4, 129, 48)

    octa = compute_octa_decorrelation(res.complex_oct, kernel_size=3)
    assert octa.shape == res.complex_oct.shape[1:]
    assert np.all(np.isfinite(octa))

    h5_path = save_dataset_h5(res, tmp_path / "cscan3d.h5")
    loaded = load_dataset_h5(h5_path)
    np.testing.assert_allclose(loaded.interferogram, res.interferogram)
    np.testing.assert_allclose(loaded.complex_oct, res.complex_oct)
    np.testing.assert_array_equal(loaded.gt_vessel_mask, res.gt_vessel_mask)
    assert loaded.config.name == cfg.name
    assert loaded.ss_structure_db is not None
    assert loaded.ms_structure_db is not None

    npz_path = save_dataset_npz(res, tmp_path / "cscan3d.npz")
    data = np.load(npz_path)
    assert "interferogram" in data and "gt_velocity_mm_s" in data
