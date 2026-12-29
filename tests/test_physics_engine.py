"""Physics verification tests for FullWaveMCEngine (coherence, Doppler, MS, motion, dispersion)."""

from __future__ import annotations

import numpy as np

from octsim.config import ExplicitVesselConfig, get_preset
from octsim.io import run_simulation
from octsim.recon import reconstruct_oct


def test_mirror_depth_and_axial_resolution():
    cfg = get_preset("doppler_tilted_vessels")
    cfg.optics.scan_mode = "bscan_doppler"
    cfg.optics.n_y = 1
    cfg.source.n_k = 1024
    cfg.source.snr_db = 120.0
    cfg.source.sampling_domain = "k_linear"
    cfg.optics.n_alines = 16
    cfg.optics.surface_z_um = 150.0
    cfg.tissue.surface_roughness_um = 0.0
    cfg.tissue.interface_rms_um = 0.0  # Smooth mirror standard.
    cfg.tissue.layers[0].number_density_um3 = 0.0
    cfg.tissue.layers[1].number_density_um3 = 0.0
    cfg.flow.explicit_vessels = []
    cfg.engine.include_fresnel_interfaces = True
    cfg.engine.max_scattering_order = 1
    cfg.recon.window = "boxcar"
    cfg.recon.zero_pad_factor = 4

    res, _ = run_simulation(cfg)
    aline = np.abs(res.complex_oct[0, :, 8])
    pk_idx = int(np.argmax(aline))
    # Surface sits at z_surf = 150 um in air (n_bg = 1.33 -> OPL = 150 * 1.33 = 199.5 um)
    expected_z = cfg.optics.surface_z_um * cfg.tissue.n_background
    assert abs(res.z_opl_um[pk_idx] - expected_z) < 5.0

    # Measure FWHM of main coherence lobe
    half = 0.5 * aline[pk_idx]
    above = np.where(aline >= half)[0]
    fwhm_um = float(res.z_opl_um[above[-1]] - res.z_opl_um[above[0]])
    # Theoretical Gaussian FWHM in air
    lc_um = cfg.source.axial_resolution_air_um
    assert 0.7 * lc_um <= fwhm_um <= 1.3 * lc_um


def test_tilted_vessel_exact_doppler_phase_and_reversal():
    cfg = get_preset("doppler_tilted_vessels")
    cfg.optics.scan_mode = "bscan_doppler"
    cfg.optics.n_y = 1
    cfg.engine.max_scattering_order = 1
    cfg.engine.include_fresnel_interfaces = False
    cfg.source.snr_db = 120.0
    cfg.optics.n_alines = 256
    # Isolate deterministic phase reversal. Intra-B-scan diffusion is
    # stochastic and its short-lag variance is tested independently.
    cfg.flow.diffusion_um2_s = 0.0

    res_fwd, _ = run_simulation(cfg)
    gt = res_fwd.ground_truth_for_bscan(0)
    c_fwd = res_fwd.complex_oct[0]
    prod_fwd = np.conj(c_fwd[:, :-1]) * c_fwd[:, 1:]

    v1 = gt["vessel_mask"].copy()
    v1[:, 128:] = False
    v1_core = v1 & (gt["expected_phase_shift_rad"] < -0.8)
    assert np.sum(v1_core[:, :-1]) > 20

    true_dphi = float(gt["expected_phase_shift_rad"][v1_core].mean())
    meas_dphi = float(np.angle(prod_fwd[v1_core[:, :-1]].sum()))
    assert abs(meas_dphi - true_dphi) / abs(true_dphi) < 0.15

    # Reverse flow sign on vessel 1 and verify measured phase flips sign accurately
    cfg_rev = cfg.model_copy(deep=True)
    cfg_rev.flow.explicit_vessels[0].peak_velocity_mm_s = -cfg.flow.explicit_vessels[0].peak_velocity_mm_s
    res_rev, _ = run_simulation(cfg_rev)
    c_rev = res_rev.complex_oct[0]
    prod_rev = np.conj(c_rev[:, :-1]) * c_rev[:, 1:]
    meas_rev = float(np.angle(prod_rev[v1_core[:, :-1]].sum()))
    assert meas_rev > 0.0
    assert abs(meas_rev + meas_dphi) / abs(meas_dphi) < 0.15


def test_transverse_vessel_zero_mean_phase_and_decorrelation():
    cfg = get_preset("doppler_tilted_vessels")
    cfg.optics.scan_mode = "bscan_doppler"
    cfg.optics.n_y = 1
    cfg.engine.max_scattering_order = 1
    cfg.engine.include_fresnel_interfaces = False
    cfg.source.snr_db = 120.0
    cfg.optics.n_alines = 128
    cfg.flow.explicit_vessels = [
        ExplicitVesselConfig(
            center_um=(0.0, 0.0, 260.0),
            length_um=300.0,
            radius_um=45.0,
            wall_thickness_um=6.0,
            doppler_angle_deg=90.0,
            azimuth_deg=90.0,
            peak_velocity_mm_s=0.0,
        )
    ]
    # Adjacent A-lines sample different speckle. Zero Doppler phase is
    # an ensemble prediction, so compare paired, independent phantoms.
    cfg.recon.provider = "none"

    def lag_one(speed, seed):
        cfg.engine.seed = seed
        cfg.flow.explicit_vessels[0].peak_velocity_mm_s = speed
        result, _ = run_simulation(cfg)
        mask = result.gt_vessel_mask[0, :, :-1]
        left = result.complex_oct[0, :, :-1][mask]
        right = result.complex_oct[0, :, 1:][mask]
        energy = 0.5 * (np.vdot(left,left).real + np.vdot(right,right).real)
        assert energy > 0
        return np.vdot(left,right) / energy

    seeds = range(42, 50)
    zero = np.mean([lag_one(0., seed) for seed in seeds])
    fast = np.mean([lag_one(120., seed) for seed in seeds])
    assert abs(np.angle(zero)) < 0.15
    assert abs(np.angle(fast)) < 0.20
    assert abs(fast) < abs(zero)


def test_multiple_scattering_nonzero_and_below_ss():
    cfg = get_preset("doppler_tilted_vessels")
    cfg.optics.scan_mode = "bscan_doppler"
    cfg.optics.n_y = 1
    cfg.optics.n_alines = 64
    cfg.engine.n_photons_per_aline = 250
    cfg.engine.max_scattering_order = 6
    cfg.engine.separate_ss_ms = True
    res, _ = run_simulation(cfg)
    assert res.ss_structure_db is not None
    assert res.ms_structure_db is not None
    # MS must contain real non-zero signal in turbid tissue while remaining below SS
    assert float(np.max(res.ms_structure_db)) > -115.0
    assert float(np.mean(res.ss_structure_db)) > float(np.mean(res.ms_structure_db))


def test_motion_artifact_injection_and_bulk_correction():
    cfg = get_preset("doppler_tilted_vessels")
    cfg.optics.scan_mode = "bscan_doppler"
    cfg.optics.n_y = 1
    cfg.optics.n_alines = 256
    cfg.engine.n_photons_per_aline = 200
    cfg.engine.max_scattering_order = 1
    cfg.engine.include_fresnel_interfaces = False
    cfg.flow.explicit_vessels = []
    cfg.source.snr_db = 80.0
    cfg.motion.enabled = True
    cfg.motion.axial_resp_amp_um = 2.0
    cfg.motion.axial_resp_hz = 150.0  # creates clear sinusoidal phase ramp over 6.4 ms B-scan

    res, _ = run_simulation(cfg)
    c_raw = res.complex_oct[0]

    def _bulk_inc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        v = np.conj(a) * b
        mag = np.abs(v)
        scale = np.mean(mag, axis=0, keepdims=True)
        u = v / np.maximum(mag + 0.35 * scale, 1e-20)
        return np.angle(np.sum(u, axis=0))

    raw_inc = _bulk_inc(c_raw[:, :-1], c_raw[:, 1:])
    assert float(np.std(raw_inc)) > 0.25

    c_corr = c_raw.copy()
    c_corr[:, 1:] *= np.exp(-1j * np.cumsum(raw_inc)[None, :])
    corr_inc = _bulk_inc(c_corr[:, :-1], c_corr[:, 1:])
    assert float(np.median(np.abs(corr_inc))) < 0.05
    assert float(np.std(corr_inc)) < 0.1 * float(np.std(raw_inc))


def test_lambda_linear_resampling_and_dispersion_compensation():
    cfg = get_preset("doppler_tilted_vessels")
    cfg.optics.scan_mode = "bscan_doppler"
    cfg.optics.n_y = 1
    cfg.source.sampling_domain = "lambda_linear"
    cfg.source.n_k = 512
    cfg.source.snr_db = 120.0
    cfg.source.dispersion_beta2_fs2 = 2500.0
    cfg.optics.n_alines = 16
    cfg.optics.surface_z_um = 150.0
    cfg.tissue.surface_roughness_um = 0.0
    cfg.tissue.interface_rms_um = 0.0  # Smooth mirror standard.
    cfg.tissue.layers[0].number_density_um3 = 0.0
    cfg.tissue.layers[1].number_density_um3 = 0.0
    cfg.flow.explicit_vessels = []
    cfg.engine.include_fresnel_interfaces = True
    cfg.engine.max_scattering_order = 1

    res, _ = run_simulation(cfg)
    uncomp_peak = float(np.max(np.abs(res.complex_oct[0, :, 8])))

    cfg_comp = cfg.recon.model_copy(deep=True)
    cfg_comp.dispersion_comp_beta2_fs2 = 2500.0
    cplx_comp, _, _ = reconstruct_oct(res.interferogram[0], cfg.source, cfg_comp)
    comp_peak = float(np.max(np.abs(cplx_comp[:, 8])))
    assert comp_peak > uncomp_peak * 1.15


def test_simulation_progress_monotonic_and_cancel():
    import threading

    import pytest

    from octsim.io import SimulationCancelled

    cfg = get_preset("doppler_tilted_vessels")
    cfg.optics.scan_mode = "bscan_doppler"
    cfg.optics.n_y = 1
    cfg.source.n_k = 128
    cfg.optics.n_alines = 64
    cfg.engine.n_photons_per_aline = 64
    cfg.engine.max_scattering_order = 1
    cfg.recon.provider = "none"

    events: list[tuple[float, str]] = []
    res, _ = run_simulation(cfg, progress_cb=lambda f, m: events.append((f, m)))
    assert len(events) >= 5
    fracs = [f for f, _ in events]
    assert fracs[0] < 0.2
    assert any(0.15 < f < 0.95 for f in fracs)
    assert fracs[-1] == 1.0
    assert all(a <= b for a, b in zip(fracs, fracs[1:], strict=False))
    assert res.flow_volume is None

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(SimulationCancelled):
        run_simulation(cfg, cancel_event=cancel)


def test_dense_tissue_speckle_fill_fraction():
    cfg = get_preset("doppler_tilted_vessels")
    cfg.optics.scan_mode = "bscan_doppler"
    cfg.optics.n_y = 1
    cfg.source.n_k = 256
    cfg.optics.n_alines = 128
    cfg.engine.max_scattering_order = 1
    cfg.engine.include_fresnel_interfaces = False
    cfg.source.snr_db = 80.0
    res, _ = run_simulation(cfg)

    gt = res.ground_truth_for_bscan(0)
    dermis = gt["tissue_labels"] == 2
    assert int(np.sum(dermis)) > 500
    s_db = res.structure_db[0]
    fill_frac = float(np.mean(s_db[dermis] > -40.0))
    assert fill_frac > 0.70, f"Tissue dermis speckle too sparse: fill_frac={fill_frac:.3f}"
    # Fully developed speckle contrast (std/mean of linear amplitude in dermis)
    amp = np.abs(res.complex_oct[0])[dermis]
    contrast = float(np.std(amp) / max(float(np.mean(amp)), 1e-12))
    assert 0.25 < contrast < 1.5, f"Unrealistic speckle contrast: {contrast:.3f}"


def test_cscan_3d_varies_across_y_for_all_modes():
    for mode in ("bscan_doppler", "cscan_3d"):
        cfg = get_preset("doppler_tilted_vessels")
        cfg.source.n_k = 512
        cfg.optics.scan_mode = mode  # type: ignore[assignment]
        cfg.optics.n_alines = 48
        cfg.optics.n_y = 4
        cfg.engine.n_photons_per_aline = 32
        cfg.engine.max_scattering_order = 1
        cfg.recon.provider = "none"

        res, ph = run_simulation(cfg)
        assert res.complex_oct.shape == (4, 513, 48)
        half_y = 0.5 * (ph.shape[1] - 1) * ph.voxel_size_um[1]
        np.testing.assert_allclose(res.y_um, np.linspace(-half_y, half_y, 4))
        for b in range(1, 4):
            diff_db = float(np.mean(np.abs(res.structure_db[b] - res.structure_db[0])))
            assert diff_db > 1.0, f"mode={mode} B-scan {b} matches B-scan 0 (diff={diff_db:.3f} dB)"
        # Tilted vessels shift depth with Y -> ground truth vessel masks must differ across Y
        assert int(np.sum(res.gt_vessel_mask[0] != res.gt_vessel_mask[-1])) > 0


def test_default_3d_presets_produce_distinct_y_bscans():
    for name in (
        "doppler_tilted_vessels",
        "stochastic_microvasculature",
        "vascular_tree_3d_cscan",
        "retinal_840nm",
    ):
        cfg = get_preset(name)
        assert cfg.optics.scan_mode == "cscan_3d", f"{name} should default to cscan_3d"
        assert cfg.optics.n_y > 1, f"{name} should default to n_y > 1"

    cfg = get_preset("doppler_tilted_vessels")
    # Preserve default scan_mode, n_y, n_k (for full depth range); trim only A-lines/photons
    cfg.source.n_k = 512
    cfg.optics.n_alines = 48
    cfg.engine.n_photons_per_aline = 32
    cfg.engine.max_scattering_order = 1
    cfg.recon.provider = "none"

    res, _ = run_simulation(cfg)
    assert res.complex_oct.shape[0] == 16
    diff_db = float(np.mean(np.abs(res.structure_db[0] - res.structure_db[-1])))
    assert diff_db > 1.0, f"Default doppler_tilted_vessels B-scans do not differ across Y (diff={diff_db:.3f} dB)"
    assert int(np.sum(res.gt_vessel_mask[0] != res.gt_vessel_mask[-1])) > 0
