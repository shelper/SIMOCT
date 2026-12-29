"""Sign, normalization and applicability of moving collision phases."""

import math

import numpy as np
import pytest

from octsim.config import SimulationConfig
from octsim.engines import FullWaveMCEngine
from octsim.engines.geometry import motion_opl
from octsim.ms_validation import particle_reference
from octsim.phantom import build_phantom
from octsim.phantom.manifest import PhantomManifest, Region


def flow_scene(tmp_path):
    spec = PhantomManifest(
        volume="blood.h5",
        axes="zyx",
        velocity_units="mm/s",
        origin_xyz_um=(-40.0, -40.0, 0.0),
        spacing_zyx_um=(5.0,) * 3,
        regions={
            3: Region(
                dynamics="blood", n_medium=1.36, number_density_um3=0.005, mu_s_override_mm_inv=18.0, g_override=0.7
            )
        },
    )
    labels = np.full((40, 16, 16), 3, dtype=np.uint8)
    path = tmp_path / "blood.phantom.json"
    spec.save(path, labels)
    cfg = SimulationConfig()
    cfg.source.n_k = 64
    cfg.source.rolloff_db_per_mm = 0.0
    cfg.optics.scan_rate_hz = 100000.0
    cfg.optics.n_alines = 1
    cfg.optics.focal_depth_um = 100.0
    cfg.optics.n_bscan_repeats = 2
    cfg.optics.scan_mode = "bm_scan_octa"
    cfg.optics.inter_bscan_dt_s = 2e-5
    cfg.engine.max_scattering_order = 5
    cfg.engine.separate_ss_ms = True
    cfg.engine.n_photons_per_aline = 4096
    cfg.flow.diffusion_um2_s = 0.0
    cfg.flow.external.enabled = True
    cfg.flow.external.kind = "manifest"
    cfg.flow.external.path = str(path)
    return cfg, build_phantom(cfg)


def test_moving_collisions_include_last_return_and_bulk_motion_once(tmp_path):
    cfg, ph = flow_scene(tmp_path)

    def trace(v):
        ph.velocity_um_s[2].fill(v)
        return FullWaveMCEngine(cfg, ph).run()

    still = trace(0)
    np.testing.assert_array_equal(still.e_ms[0], still.e_ms[1])
    assert np.linalg.norm(still.e_ms[0]) > 0
    for sign in (-1, 1):
        out = trace(sign * 1000.0)
        k = out.spectrum.k_rad_um[:, None]
        # Uniform flow telescopes over all scattering events. Nearly axial
        # launch and return directions leave -2kn times displacement.
        expected = np.exp(-2j * k * 1.36 * sign * 0.02)
        error = np.linalg.norm(out.e_ms[1] - out.e_ms[0] * expected) / np.linalg.norm(out.e_ms[0])
        assert error < 0.005
    cfg.motion.enabled = True
    cfg.motion.axial_drift_um_s = 500.0
    combined = trace(1000.0)
    np.testing.assert_allclose(combined.e_ms[1], out.e_ms[1] * np.exp(-2j * k * 1.33 * 0.01), rtol=1e-5)
    cfg.engine.dynamic_ms = False
    frozen = trace(1000.0)
    np.testing.assert_allclose(frozen.e_ms[1], still.e_ms[0] * np.exp(-2j * k * 1.33 * 0.01), rtol=1e-5)
    np.testing.assert_array_equal(frozen.e_ss, combined.e_ss)


def test_moving_phase_matches_geometric_path_derivative():
    initial = np.array([1.0, 3.0, 10.0])
    final = np.array([3.0, 0.0, 30.0])
    point = np.array([0.0, 1.0, 20.0])
    direction = np.array([1.0, -4.0, 3.0])

    def length(x):
        return 1.38 * (np.linalg.norm(x - initial) + np.linalg.norm(final - x))

    unit = lambda a: a / np.linalg.norm(a)  # noqa: E731
    step = direction * 1e-5
    opl = motion_opl(1.38, *unit(point - initial), *unit(final - point), step)
    assert opl == pytest.approx((length(point + step) - length(point - step)) / 2, abs=1e-10)
    assert motion_opl(1.38, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, step) == 0
    assert math.isclose(motion_opl(1.38, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, step), 2 * 1.38 * step[2])


def test_short_lag_reference_and_long_lag_breakdown_are_distinguished():
    short, _, _, long = particle_reference()
    assert short["rms_phase_rad"] < 0.001
    assert short["relative_field_error"] < 0.01
    assert abs(short["g1_linear"] - short["g1_reference"]) < 0.001
    assert long["lag_ms"] == 8
    assert long["rms_phase_rad"] > 1.0


def test_long_lag_warning_survives_export(tmp_path):
    from octsim import run_simulation
    from octsim.io import load_dataset_h5, save_dataset_h5, save_dataset_npz

    cfg, ph = flow_scene(tmp_path)
    cfg.optics.inter_bscan_dt_s = 0.008
    cfg.recon.provider = "none"
    ph.velocity_um_s[0].fill(5000.0)
    out, _ = run_simulation(cfg, phantom=ph)
    assert not np.array_equal(out.e_ms[0], out.e_ms[1])
    assert out.ms_max_displacement_um == pytest.approx(40.0)
    assert "short-lag" in out.ms_warning
    loaded = load_dataset_h5(save_dataset_h5(out, tmp_path / "long.h5"))
    assert loaded.ms_warning == out.ms_warning
    assert loaded.ms_max_displacement_um == out.ms_max_displacement_um
    with np.load(save_dataset_npz(out, tmp_path / "long.npz")) as data:
        assert data["ms_warning"] == out.ms_warning
