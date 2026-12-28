"""Physical regressions on forward fields, before reconstruction and noise."""

import math

import numpy as np
import pytest

from octsim.config import SimulationConfig, TissueLayerConfig
from octsim.engines import FullWaveMCEngine
from octsim.engines.monte_carlo import _return_path_attenuation
from octsim.engines.transport import TRUNCATED, collection_probability, trace_leg
from octsim.optics.mie import hg_tt_params
from octsim.phantom.scene import build_phantom


def medium(labels, pitch=1.0):
    return (
        labels,
        np.array([1.0, 1.38, 1.4]),
        np.zeros_like(labels, dtype=np.float32),
        np.array([0.0, 0.002, 0.004]),
        np.array([0.0, 0.003, 0.0]),
        pitch,
        pitch,
        pitch,
        0.0,
        0.0,
    )


@pytest.mark.parametrize("pitch", [10.0, 5.0, 2.5, 1.25, 0.5])
def test_long_legs_are_independent_of_voxel_count(pitch):
    grid = medium(np.ones((round(700 / pitch), 1, 1), dtype=np.uint8), pitch)
    att, opl = _return_path_attenuation(0.1, 0.1, 699.0, 0.0, 0.0, -1.0, 699.0, *grid)
    assert opl == pytest.approx(964.62, abs=1e-8)
    assert att == pytest.approx(math.exp(-0.5 * 699 * 0.005))
    distance, opl, att, label = trace_leg(0.1, 0.1, 0.0, 0.0, 0.0, 1.0, math.inf, 699 * 0.003, *grid)
    assert label == 1
    assert distance == pytest.approx(699.0)
    assert opl == pytest.approx(964.62, abs=1e-8)
    assert att == pytest.approx(math.exp(-0.5 * 699 * 0.002))


def test_oblique_pure_absorber_then_collision_and_reciprocal_return():
    labels = np.ones((12, 1, 12), dtype=np.uint8)
    labels[3:7] = 2
    grid = medium(labels)
    grid[2][3:7] = 0.01
    # Direction (3/5, 0, 4/5). 5 µm absorber, 6 µm scattering material.
    length, opl, att, label = trace_leg(0.0, 0.0, 0.0, 0.6, 0.0, 0.8, math.inf, 0.003 * 6, *grid)
    assert label == 1
    assert length == pytest.approx(11.0)
    assert opl == pytest.approx(5 * 1.41 + 6 * 1.38)
    assert att == pytest.approx(math.exp(-0.5 * (5 * 0.004 + 6 * 0.002)))
    ret_att, ret_opl = _return_path_attenuation(6.6, 0.0, 8.8, -0.6, 0.0, -0.8, 12.0, *grid)
    assert ret_opl == pytest.approx(opl + 1.0)  # last µm outside the slab
    assert ret_att == pytest.approx(att * math.exp(-0.5 * 6 * 0.003))


def test_corner_crossings_and_incomplete_path_guard():
    labels = np.full((8, 8, 8), 2, dtype=np.uint8)
    i = np.arange(8)
    labels[i, i, i] = 1
    direction = (1 / math.sqrt(3),) * 3
    args = (0.0, 0.0, 0.0, *direction, 7 * math.sqrt(3), math.inf, *medium(labels))
    _, opl, _, _ = trace_leg(*args)
    assert opl == pytest.approx(1.38 * 7 * math.sqrt(3))
    _, opl, att, status = trace_leg(*args, crossing_limit=2)
    assert status == TRUNCATED and np.isnan(opl) and np.isnan(att)


def test_pupil_probability_uses_solid_angle_and_integrates_sharp_lobes():
    c = 0.997
    for mu in (-1.0, -0.9999, 0.0, 0.5, 0.9999, 1.0):
        assert collection_probability(mu, c, hg_tt_params(0)) == pytest.approx((1 - c) / 2, abs=1e-10)
    g = 0.99
    expected = (1 - g * g) / (2 * g) * (1 / (1 - g) - 1 / math.sqrt(1 + g * g - 2 * g * c))
    assert collection_probability(1.0, c, hg_tt_params(g)) == pytest.approx(expected, abs=1e-7)


def slab():
    cfg = SimulationConfig()
    cfg.source.n_k = 128
    cfg.source.rolloff_db_per_mm = 0.0
    cfg.source.detector_mode = "physical"
    cfg.optics.surface_z_um = 20.0
    cfg.optics.focal_depth_um = 100.0
    cfg.optics.fov_x_um = 30.0
    cfg.optics.n_alines = 12
    cfg.tissue.grid_shape = (40, 16, 16)
    cfg.tissue.voxel_size_um = (5.0, 5.0, 5.0)
    cfg.tissue.layers = [
        TissueLayerConfig(n_medium=1.38, g_override=0.65, mu_s_override_mm_inv=15.0, number_density_um3=0.005)
    ]
    cfg.tissue.ri_fluctuation_std = cfg.tissue.surface_roughness_um = cfg.tissue.heterogeneity_level = 0.0
    cfg.engine.separate_ss_ms = True
    cfg.engine.include_fresnel_interfaces = False
    cfg.engine.n_photons_per_aline = 1024
    return cfg


def test_axial_translation_applies_to_both_legs_of_ss_and_ms():
    cfg = slab()
    cfg.optics.scan_mode = "bm_scan_octa"
    cfg.optics.n_bscan_repeats = 2
    cfg.optics.scan_rate_hz = 100_000.0
    cfg.optics.inter_bscan_dt_s = 0.008
    cfg.motion.enabled = True
    cfg.motion.axial_drift_um_s = 0.05 / cfg.optics.inter_bscan_dt_s
    out = FullWaveMCEngine(cfg).run()
    expected = np.exp(-2j * out.spectrum.k_rad_um * cfg.tissue.n_background * 0.05)[:, None]
    for component in (out.e_ss, out.e_ms):
        assert np.linalg.norm(component[0]) > 0
        np.testing.assert_allclose(component[1], component[0] * expected, rtol=2e-5, atol=1e-10)


def test_interface_gain_is_independent_of_diffuse_gains():
    cfg = slab()
    cfg.engine.include_fresnel_interfaces = True
    cfg.engine.ss_field_gain = cfg.engine.ms_field_gain = 0.0
    cfg.optics.focal_depth_um = cfg.optics.surface_z_um
    field = FullWaveMCEngine(cfg).run()
    r = (1.33 - 1.38) / (1.33 + 1.38)
    expected = r * np.exp(-2j * field.spectrum.k_rad_um * 20 * 1.33)
    np.testing.assert_allclose(field.e_ss[0, :, 0], expected, rtol=1e-6)
    assert not np.any(field.e_ms)
    cfg.engine.interface_field_gain = 0.2
    np.testing.assert_allclose(FullWaveMCEngine(cfg).run().e_sample, field.e_sample * 0.2, rtol=1e-6)


def test_scattering_order_and_gains_are_separate():
    cfg = slab()
    ph = build_phantom(cfg)
    initial = FullWaveMCEngine(cfg, ph).run()
    assert np.any(initial.e_ms)
    cfg.engine.ms_field_gain = 0.25
    cfg.engine.ss_field_gain = 2.0
    scaled = FullWaveMCEngine(cfg, ph).run()
    np.testing.assert_allclose(scaled.e_ss, 2 * initial.e_ss)
    np.testing.assert_allclose(scaled.e_ms, 0.25 * initial.e_ms)
    cfg.engine.max_scattering_order = 1
    single = FullWaveMCEngine(cfg, ph).run()
    np.testing.assert_array_equal(single.e_ss, scaled.e_ss)
    assert not np.any(single.e_ms)


def test_identical_cloud_and_photon_streams_on_finer_grid():
    cfg = slab()
    ph = build_phantom(cfg)
    a = FullWaveMCEngine(cfg, ph).run()
    ph.labels = np.repeat(ph.labels, 16, axis=0)
    ph.dn_field = np.zeros_like(ph.labels, dtype=np.float32)
    ph.voxel_size_um = (5 / 16, 5.0, 5.0)
    b = FullWaveMCEngine(cfg, ph).run()
    for first, second in ((a.e_ss, b.e_ss), (a.e_ms, b.e_ms)):
        assert np.linalg.norm(first) > 0.0
        np.testing.assert_allclose(first, second, rtol=1e-5, atol=2e-10)


def test_photon_budget_scales_each_launched_field_as_inverse_sqrt_n(monkeypatch):
    import octsim.engines.monte_carlo as mc

    cfg = slab()
    n = cfg.engine.n_photons_per_aline
    initial = FullWaveMCEngine(cfg).run()
    launch = mc.generate_stratified_pupil_offsets

    def padded_pupil(count, width):
        # Preserve the original streams. Additional rays miss the entire sample.
        x, y = launch(count, width)
        x[n:] = y[n:] = 1e6
        return x, y

    monkeypatch.setattr(mc, "generate_stratified_pupil_offsets", padded_pupil)
    cfg.engine.n_photons_per_aline = 4 * n
    padded = FullWaveMCEngine(cfg).run()
    assert np.any(initial.e_ms)
    np.testing.assert_allclose(padded.e_ms, initial.e_ms / 2, rtol=1e-6)
    np.testing.assert_array_equal(padded.e_ss, initial.e_ss)
