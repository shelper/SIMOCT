"""Independent analytic and synthetic standards for P0 detector and gain calibration."""

import numpy as np
import pytest

from octsim.calibration import fit_detector, fit_scattering_gains
from octsim.config import DetectorConfig, EngineConfig, SimulationConfig, SourceConfig
from octsim.engines import apply_detector_model
from octsim.optics.spectrum import build_spectrum_grid


def test_fixed_detector_fringe_scales_linearly_and_round_trips(tmp_path):
    cfg = SimulationConfig()
    source = cfg.source
    source.detector_mode = "physical"
    source.detector = DetectorConfig(sample_power=4.0, reference_power=9.0, gain=5.0, offset=7.0)
    spec = build_spectrum_grid(source)
    sample = np.ones((source.n_k, 3), dtype=complex) * (0.25 + 0.7j)
    result = apply_detector_model(sample, spec, source)
    np.testing.assert_allclose(result[:, 0], 7 + 15 * spec.s_k, rtol=1e-6)
    doubled = apply_detector_model(2 * sample, spec, source)
    np.testing.assert_allclose(doubled - 7, 2 * (result - 7), atol=1e-5)
    sample[:, 1:] *= 100
    np.testing.assert_array_equal(apply_detector_model(sample, spec, source)[:, 0], result[:, 0])
    source.balanced_detection = False
    port = apply_detector_model(sample, spec, source)
    np.testing.assert_allclose(port[:, 0], 7 + 2.5 * spec.s_k * abs(3.5 + 1.4j) ** 2, rtol=1e-6)
    cfg.engine.ms_field_gain = 0.3
    assert SimulationConfig.from_yaml(cfg.to_yaml(tmp_path / "calibration.yaml")) == cfg


def test_legacy_relative_detector_stays_available():
    source = SourceConfig(snr_db=120)
    spec = build_spectrum_grid(source)
    sample = np.ones((source.n_k, 1))
    assert source.detector_mode == "relative"
    np.testing.assert_allclose(
        apply_detector_model(2 * sample, spec, source), 4 * apply_detector_model(sample, spec, source)
    )


def test_reference_only_noise_and_quadrature_sample_shot_noise():
    d = DetectorConfig(gain=3.0, reference_power=2.0, read_noise_std=0.3, shot_variance_per_power=0.4)
    source = SourceConfig(detector_mode="physical", n_k=64, detector=d, rin_level=0.07)
    spec = build_spectrum_grid(source)
    for sample in (0j, 2j):
        # Pure quadrature has zero balanced mean but nonzero port power.
        expected = 0.3**2 + 0.4 * (2 + abs(sample) ** 2) * spec.s_k + (0.07 * 3 * 2 * spec.s_k) ** 2
        y = apply_detector_model(np.full((64, 4096), sample), spec, source, rng=np.random.default_rng(91))
        assert abs(y.mean()) < 0.02
        assert y.var(axis=1).mean() == pytest.approx(expected.mean(), rel=0.02)
    d = source.detector
    d.reference_power = d.sample_power = 0
    y = apply_detector_model(np.ones((64, 4096)), spec, source)
    assert y.std() == pytest.approx(0.3, rel=0.01)


@pytest.mark.parametrize("domain", ["k_linear", "lambda_linear"])
def test_fit_detector_recovers_known_inputs(domain):
    source = SourceConfig(n_k=256, sampling_domain=domain, dispersion_beta2_fs2=180.0)
    source.detector.sample_power = 4.0
    source.detector.reference_power = 2.0
    spec = build_spectrum_grid(source)
    # Independent analytical spectra. +-1/sqrt(2) has unit unbiased sample variance.
    signs = np.array([-1.0, 1.0])[:, None] / np.sqrt(2)
    gain, offset, shot, read, rin, rolloff = 7.0, 0.7, 0.55, 0.3, 0.02, 4.1
    powers = np.array([0.1, 1.0, 2.0, 4.0])
    delays = np.array([36.0, 115.0, 198.0, 340.0])
    dark = offset + signs * read * np.ones_like(spec.s_k)
    p = powers[:, None, None] * spec.s_k
    refs = offset + signs * np.sqrt(read**2 + shot * p + (gain * rin * p) ** 2)
    phase = 2 * delays[:, None, None] * spec.k_rad_um + spec.disp_phase_rad + 0.83
    envelope = 2 * gain * np.sqrt(4 * 2) * 0.013 * spec.s_k * 10 ** (-rolloff * delays[:, None, None] / 20000)
    mirrors = offset + envelope * np.cos(phase) + signs * read
    fitted = fit_detector(
        source,
        dark=dark,
        reference_powers=powers,
        reference_only=refs,
        delays_um=delays,
        reflector=mirrors,
        reflector_field=0.013,
    )
    assert source.detector_mode == "relative"
    assert fitted.detector_mode == "physical"
    assert fitted.rolloff_db_per_mm == pytest.approx(rolloff)
    assert fitted.detector.gain == pytest.approx(gain)
    assert fitted.detector.offset == pytest.approx(offset)
    assert fitted.detector.shot_variance_per_power == pytest.approx(shot)
    assert fitted.detector.read_noise_std == pytest.approx(read)
    assert fitted.rin_level == pytest.approx(rin)
    with pytest.raises(ValueError, match="distinct"):
        fit_detector(
            source,
            dark=dark,
            reference_powers=powers,
            reference_only=refs,
            delays_um=np.ones_like(delays),
            reflector=mirrors,
            reflector_field=0.013,
        )


def test_fit_scattering_needs_independent_dilute_and_slab_standards():
    engine = EngineConfig()
    data = dict(
        dilute_ss_power=[0.5, 1.0],
        dilute_measured=[2.0, 4.0],
        slab_ss_power=[1.0, 2.0, 3.0],
        slab_ms_power=[4.0, 8.0, 16.0],
        slab_measured=[5.0, 10.0, 16.0],
    )
    gains = fit_scattering_gains(engine, **data)
    assert gains.ss_field_gain == pytest.approx(2.0)
    assert gains.ms_field_gain == pytest.approx(0.5)
    assert engine.ss_field_gain == engine.ms_field_gain == 1
    with pytest.raises(ValueError, match="nonzero"):
        fit_scattering_gains(engine, **(data | {"dilute_ss_power": [0.0, 0.0]}))
    with pytest.raises(ValueError, match="Insufficient"):
        fit_scattering_gains(engine, **(data | {"slab_measured": [1.0, 2.0, 3.0]}))
