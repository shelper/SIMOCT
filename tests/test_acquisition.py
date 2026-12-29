"""P1 integration tests of scan, pose, instrument and physical ground truth."""

import math

import numpy as np
import pytest

from octsim import get_preset, run_simulation
from octsim.config import SimulationConfig, TissueLayerConfig
from octsim.engines import FullWaveMCEngine
from octsim.io import load_dataset_h5, save_dataset_h5, save_dataset_npz
from octsim.motion.artifacts import generate_motion_trajectory
from octsim.motion.pose import POSE_HEADER, beam_frames
from octsim.optics.spectrum import build_spectrum_grid


def slab():
    cfg = SimulationConfig()
    cfg.optics.fov_x_um = 16.0
    cfg.optics.n_alines = 3
    cfg.optics.scan_rate_hz = 100000.0
    cfg.optics.focal_depth_um = 20.0
    cfg.optics.surface_z_um = 20.0
    cfg.source.n_k = 64
    cfg.source.detector_mode = "physical"
    cfg.source.rolloff_db_per_mm = 0.0
    cfg.engine.separate_ss_ms = True
    cfg.engine.max_scattering_order = 1
    cfg.engine.n_photons_per_aline = 128
    cfg.tissue.grid_shape = (32, 20, 20)
    cfg.tissue.voxel_size_um = (5.0, 5.0, 5.0)
    cfg.tissue.layers = [
        TissueLayerConfig(
            n_medium=1.4, thickness_um=200.0, number_density_um3=0.0, mu_s_override_mm_inv=0.0, g_override=0.8
        )
    ]
    cfg.tissue.ri_fluctuation_std = cfg.tissue.surface_roughness_um = cfg.tissue.heterogeneity_level = 0.0
    cfg.recon.provider = "none"
    return cfg


def test_scan_timestamps_flyback_coverage_and_pose_validation():
    cfg = get_preset("bm_scan_octa")
    cfg.optics.inter_bscan_dt_s = 0.0005
    with pytest.raises(ValueError, match="flyback"):
        generate_motion_trajectory(cfg.optics, cfg.motion)
    cfg.optics.inter_bscan_dt_s = 0.005
    tr = generate_motion_trajectory(cfg.optics, cfg.motion)
    np.testing.assert_allclose(np.diff(tr.t_s, axis=0), 0.005)
    cfg.motion.pose_table = [(0.0, 0, 0, 0, 1, 0, 0, 0), (0.0002, 0, 0, 0, 1, 0, 0, 0)]
    with pytest.raises(ValueError, match="cover"):
        generate_motion_trajectory(cfg.optics, cfg.motion)
    cfg.motion.pose_table.reverse()
    with pytest.raises(ValueError, match="increasing"):
        generate_motion_trajectory(cfg.optics, cfg.motion)
    cfg.motion.pose_table = None
    with pytest.raises(ValueError, match="unit quaternions"):
        generate_motion_trajectory(cfg.optics, cfg.motion, pose_fn=lambda t: (0, 0, 0, 0, 0, 0, 0))


def test_identity_and_short_arc_pose_csv_match_analytic_rotation(tmp_path):
    cfg = slab()
    cfg.tissue.layers[0].number_density_um3 = 0.004
    cfg.tissue.layers[0].mu_s_override_mm_inv = 18.0
    cfg.engine.max_scattering_order = 4
    cfg.engine.n_photons_per_aline = 1024
    cfg.motion.pivot_um = (5.0, 3.0, 80.0)
    pose = lambda t: (t * 1e3, 0.0, 0.0, math.cos(2000 * t), 0.0, math.sin(2000 * t), 0.0)  # noqa: E731
    original = FullWaveMCEngine(cfg).run()
    identity = FullWaveMCEngine(cfg, pose_fn=lambda t: pose(0.0)).run()
    np.testing.assert_array_equal(identity.e_sample, original.e_sample)
    function = FullWaveMCEngine(cfg, pose_fn=pose).run()
    csv = tmp_path / "pose.csv"
    end = pose(0.001 / 10)
    np.savetxt(
        csv,
        [[0, *pose(0.0)], [0.0001, *end[:3], *(-np.array(end[3:]))]],
        delimiter=",",
        header=POSE_HEADER,
        comments="",
    )
    cfg.motion.pose_csv = str(csv)
    table = FullWaveMCEngine(cfg).run()
    for a, b, base in [(table.e_ss, function.e_ss, original.e_ss), (table.e_ms, function.e_ms, original.e_ms)]:
        assert np.linalg.norm(a - base) > 1e-6
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=2e-9)
    origins, R = beam_frames(table.trajectory.scan_x_um, 0.0, table.trajectory.poses[0], np.array(cfg.motion.pivot_um))
    pivot = np.array(cfg.motion.pivot_um)
    recovered = pivot + table.trajectory.poses[0, :, :3] + np.einsum("nij,nj->ni", R, origins - pivot)
    np.testing.assert_allclose(recovered[:, 0], table.trajectory.scan_x_um, atol=1e-10)
    np.testing.assert_allclose(recovered[:, 1:], 0, atol=1e-10)


def test_tilted_interface_and_scatterer_have_ray_integrated_opl():
    cfg = slab()
    theta = 0.18
    cfg.optics.n_alines = 1
    cfg.motion.pivot_um = (0.0, 0.0, 20.0)
    cfg.tissue.layers[0].number_density_um3 = 0.003
    cfg.tissue.layers[0].mu_s_override_mm_inv = 3.0
    cfg.engine.include_fresnel_interfaces = False

    def pose(t):
        return (0.0, 0.0, 0.0, math.cos(theta / 2), 0.0, math.sin(theta / 2), 0.0)

    engine = FullWaveMCEngine(cfg, pose_fn=pose)
    cloud = engine.phantom.scatterers
    cloud.static_pos_um = np.array([[-40 * math.tan(theta), 0.0, 60.0]])
    cloud.static_amp = np.ones(1)
    out = engine.run()
    field = out.e_ss[0, :, 0]
    assert np.linalg.norm(field) > 0
    path = 20 * 1.33 + 40 * 1.40 / math.cos(theta)
    np.testing.assert_allclose(field[1:] / field[:-1], np.exp(-2j * np.diff(out.spectrum.k_rad_um) * path), atol=1e-6)


def test_rotation_velocity_ground_truth_and_replay(tmp_path):
    cfg = slab()
    cfg.optics.exposure_s = 4e-6
    cfg.optics.beam_motion = "continuous"
    cfg.motion.pivot_um = (0.0, 0.0, 20.0)

    def pose(t):
        return (0.0, 0.0, 200 * t, math.cos(t * 500), 0.0, math.sin(t * 500), 0.0)

    result, ph = run_simulation(cfg, pose_fn=pose)
    ix = 2
    inside = result.gt_tissue_labels[0, :, ix] == 1
    assert inside.any()
    # v_z = d_dot_z - omega_y * x
    np.testing.assert_allclose(result.gt_velocity_mm_s[0, 2, inside, ix], -7.8, atol=1e-5)
    assert not result.gt_intrinsic_velocity_mm_s.any()
    loaded = load_dataset_h5(save_dataset_h5(result, tmp_path / "data.h5"))
    assert result.phantom_id == loaded.phantom_id and result.phantom_id
    replay = FullWaveMCEngine(loaded.config, ph, trajectory=loaded.trajectory).run()
    np.testing.assert_array_equal(replay.interferogram, result.interferogram)
    np.testing.assert_array_equal(replay.e_ss, loaded.e_ss)
    with np.load(save_dataset_npz(result, tmp_path / "data.npz")) as data:
        np.testing.assert_array_equal(data["acquisition_sample_poses"], loaded.trajectory.sample_poses)
        np.testing.assert_array_equal(data["e_ms"], loaded.e_ms)


@pytest.mark.parametrize("speed", [5000.0, 20000.0])
def test_simultaneous_exposure_integrates_fringe_and_incoherent_power(speed):
    cfg = slab()
    cfg.optics.exposure_s = 10e-6

    def pose(t):
        return (0.0, 0.0, speed * t, 1.0, 0.0, 0.0, 0.0)

    cfg.optics.exposure_samples = 1
    midpoint = FullWaveMCEngine(cfg, pose_fn=pose).run()
    cfg.optics.exposure_samples = 5
    coarse = FullWaveMCEngine(cfg, pose_fn=pose).run()
    cfg.optics.exposure_samples = 13
    fine = FullWaveMCEngine(cfg, pose_fn=pose).run()
    ratio = coarse.e_ss / fine.e_ss
    assert np.max(abs(np.angle(ratio))) < 0.01
    assert np.max(abs(20 * np.log10(abs(ratio)))) < 0.1
    expected = np.sinc(1.33 * speed * 1e-5 * fine.spectrum.k_rad_um / np.pi)
    np.testing.assert_allclose(abs(fine.e_ss[0, :, 0] / midpoint.e_ss[0, :, 0]), expected, atol=0.002)
    cfg.source.balanced_detection = False
    cfg.source.detector.reference_power = 0.0
    port = FullWaveMCEngine(cfg, pose_fn=pose).run()
    np.testing.assert_allclose(
        port.interferogram[0, :, 0], 0.5 * port.spectrum.s_k * abs(midpoint.e_ss[0, :, 0]) ** 2, rtol=1e-5
    )


def test_continuous_beam_and_swept_phase_follow_sample_clock():
    cfg = slab()
    cfg.optics.n_alines = 3
    cfg.optics.beam_motion = "continuous"
    k = np.linspace(4.3, 5.3, 64) ** 1.01
    t = (np.arange(64) / 63) ** 1.2 * 1e-5
    cfg.source.measured_k_rad_um = list(k)
    cfg.source.sample_offsets_s = list(t)
    cfg.source.sweep_nodes = 64

    def pose(now):
        return (0.0, 0.0, 5000 * now, 1.0, 0.0, 0.0, 0.0)

    exact = FullWaveMCEngine(cfg, pose_fn=pose).run()
    baseline = FullWaveMCEngine(cfg).run()
    np.testing.assert_allclose(exact.trajectory.sample_x_um[1], 8 * (t - 0.5e-5) / 1e-5, atol=1e-12)
    np.testing.assert_allclose(
        np.angle(exact.e_ss[0, :, 0] / baseline.e_ss[0, :, 0]), -2 * k * 1.33 * 5000 * t, atol=0.001
    )
    cfg.source.sweep_nodes = 8
    sparse = FullWaveMCEngine(cfg, pose_fn=pose).run()
    ratio = sparse.e_ss / exact.e_ss
    assert np.max(abs(np.angle(ratio))) < 0.01
    assert np.max(abs(20 * np.log10(abs(ratio)))) < 0.1
    cfg.source.measured_k_rad_um[4] = k[3]
    with pytest.raises(ValueError, match="monotone"):
        build_spectrum_grid(cfg.source)


def test_raster_blur_matches_integrated_point_weight():
    cfg = slab()
    cfg.optics.focal_depth_um = 60.0
    cfg.engine.include_fresnel_interfaces = False
    cfg.tissue.layers[0].number_density_um3 = 0.005
    cfg.tissue.layers[0].mu_s_override_mm_inv = 1.0
    engine = FullWaveMCEngine(cfg)
    cloud = engine.phantom.scatterers
    cloud.static_pos_um = np.array([[0.0, 0.0, 60.0]])
    cloud.static_amp = np.ones(1)
    parked = engine.run().e_ss[0, :, 1]
    cfg.optics.beam_motion = "continuous"
    cfg.optics.exposure_s = 1e-5
    coarse = engine.run().e_ss[0, :, 1]
    cfg.optics.exposure_samples = 17
    fine = engine.run().e_ss[0, :, 1]
    x = cfg.optics.dx_scan_um / (math.sqrt(2) * cfg.optics.beam_waist_um)
    expected = math.sqrt(math.pi) * math.erf(x) / (2 * x)
    np.testing.assert_allclose(fine / parked, expected, atol=1e-6)
    assert np.max(abs(np.angle(coarse / fine))) < 0.01
    assert np.max(abs(20 * np.log10(abs(coarse / fine)))) < 0.1


def axial_tube():
    from octsim.config import ExplicitVesselConfig

    cfg = slab()
    cfg.optics.focal_depth_um = 80.0
    cfg.optics.n_alines = 1
    cfg.engine.include_fresnel_interfaces = False
    cfg.flow.diffusion_um2_s = 0.0
    cfg.flow.explicit_vessels = [
        ExplicitVesselConfig(
            center_um=(0.0, 0.0, 80.0),
            length_um=90.0,
            radius_um=18.0,
            wall_thickness_um=0.0,
            doppler_angle_deg=0.0,
            peak_velocity_mm_s=20.0,
        )
    ]
    return cfg


def test_axial_particle_midpoint_has_analytic_sinc_washout():
    cfg = axial_tube()
    cfg.optics.exposure_s = 1e-5
    cfg.optics.exposure_samples = 1
    engine = FullWaveMCEngine(cfg)
    cloud = engine.phantom.scatterers
    # Isolate a centerline particle, far from the periodic seam and either wall.
    cloud.dyn_amp.fill(0.0)
    cloud.dyn_amp[0] = 1.0
    cloud.dyn_s0_um[0] = 45.0
    cloud.dyn_pos0_um[0] = (0.0, 0.0, 80.0)
    cloud.dyn_speed_um_s[0] = 20000.0
    cloud.dyn_vel_um_s[0] = (0.0, 0.0, 20000.0)
    analytic = engine.run().e_ss
    cfg.optics.exposure_samples = 15
    reference = engine.run().e_ss
    assert np.linalg.norm(reference) > 0
    assert np.max(abs(np.angle(analytic / reference))) < 0.01
    assert np.max(abs(20 * np.log10(abs(analytic / reference)))) < 0.1


def test_pulsatile_velocity_adds_bulk_in_lab_once():
    cfg = axial_tube()
    cfg.flow.explicit_vessels[0].pulsatility_amp = 0.5
    cfg.flow.explicit_vessels[0].heart_rate_hz = 10.0
    cfg.optics.scan_mode = "bm_scan_octa"
    cfg.optics.n_bscan_repeats = 2
    cfg.optics.inter_bscan_dt_s = 0.025
    result, _ = run_simulation(cfg, pose_fn=lambda t: (0.0, 0.0, 100 * t, 1.0, 0.0, 0.0, 0.0))
    local = result.gt_intrinsic_velocity_mm_s[:, 2]
    assert local[0].max() > 10.0
    assert local[1].max() == pytest.approx(1.5 * local[0].max(), rel=1e-5)
    np.testing.assert_allclose((result.gt_velocity_mm_s[:, 2] - local)[local > 0], 0.1, atol=3e-6)


def test_reuse_field_with_both_detectors_and_descending_sweep():
    from octsim.engines import apply_detector_model

    cfg = slab()
    cfg.source.measured_k_rad_um = np.linspace(5.45, 4.0, 64).tolist()
    cfg.engine.n_anchor_wavelengths = 3
    out = FullWaveMCEngine(cfg).run()
    sample = out.e_sample[0]
    expected = apply_detector_model(sample, out.spectrum, cfg.source)
    np.testing.assert_allclose(expected, out.interferogram[0], atol=1e-7)
    cfg.source.detector_mode = "relative"
    cfg.source.snr_db = 120.0
    relative = apply_detector_model(sample, out.spectrum, cfg.source)
    assert np.linalg.norm(expected - relative) > 0
    assert cfg.source.lambda_max_um == pytest.approx(2 * np.pi / 4.0)
    assert cfg.source.lambda_min_um == pytest.approx(2 * np.pi / 5.45)


def test_nonzero_manifest_origin_matches_rigid_translation(tmp_path):
    from octsim.phantom.manifest import PhantomManifest, Region

    cfg = slab()
    cfg.flow.external.enabled = True
    cfg.flow.external.kind = "manifest"
    shifted = cfg.model_copy(deep=True)
    for i, model in enumerate([cfg, shifted]):
        spec = PhantomManifest(
            volume=f"slab{i}.h5",
            axes="zyx",
            velocity_units="mm/s",
            origin_xyz_um=(-50.0, -50.0, i * 30.0),
            spacing_zyx_um=(5.0,) * 3,
            regions={2: Region(n_medium=1.43, number_density_um3=0.002, g_override=0.75, mu_s_override_mm_inv=15.0)},
        )
        path = tmp_path / f"slab{i}.phantom.json"
        spec.save(path, np.full((32, 20, 20), 2, dtype=np.uint8))
        model.flow.external.path = str(path)
        model.engine.max_scattering_order = 4
        model.engine.n_photons_per_aline = 512
    a, _ = run_simulation(cfg, pose_fn=lambda t: (0.0, 0.0, 30.0, 1.0, 0.0, 0.0, 0.0))
    b, _ = run_simulation(shifted)
    assert np.linalg.norm(a.e_ms) > 0
    np.testing.assert_array_equal(a.e_ss, b.e_ss)
    np.testing.assert_array_equal(a.e_ms, b.e_ms)
    np.testing.assert_array_equal(a.gt_tissue_labels, b.gt_tissue_labels)
    assert a.phantom_id != b.phantom_id


def test_instantaneous_single_line_retains_nonzero_velocity():
    cfg = slab()
    cfg.optics.n_alines = 1

    def pose(t):
        return (0.0, 0.0, 500 * t, math.cos(3 * t), 0.0, math.sin(3 * t), 0.0)

    tr = generate_motion_trajectory(cfg.optics, cfg.motion, pose_fn=pose)
    np.testing.assert_allclose(tr.translation_rate[0, 0], [0.0, 0.0, 500.0])
    np.testing.assert_allclose(tr.rotation_rate[0, 0], [0.0, 6.0, 0.0])
    cfg.motion.pose_table = [(0.0, *pose(0.0)), (0.1, *pose(0.1))]
    native = generate_motion_trajectory(cfg.optics, cfg.motion)
    np.testing.assert_allclose(native.translation_rate, tr.translation_rate)
    np.testing.assert_allclose(native.rotation_rate, tr.rotation_rate)
