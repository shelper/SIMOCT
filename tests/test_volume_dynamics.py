"""Imported material, velocity and particle-history standards."""

import numpy as np
import pytest

from octsim.config import ExplicitVesselConfig, SimulationConfig, TissueLayerConfig
from octsim.phantom import BLOOD_LABEL, build_phantom
from octsim.phantom.dynamics import ParticleHistory, VolumeFlow
from octsim.phantom.manifest import PhantomManifest, Region, voxelize_meshes


def manifest(regions):
    return PhantomManifest(
        volume="volume.h5",
        axes="zyx",
        velocity_units="mm/s",
        origin_xyz_um=(-50.0, -50.0, 0.0),
        spacing_zyx_um=(5.0,) * 3,
        regions=regions,
    )


def imported(path):
    cfg = SimulationConfig()
    cfg.flow.external.enabled = True
    cfg.flow.external.kind = "manifest"
    cfg.flow.external.path = str(path)
    cfg.flow.diffusion_um2_s = 0.0
    return cfg


def test_round_trip_parametric_tube_and_index_field(tmp_path):
    cfg = SimulationConfig()
    cfg.tissue.grid_shape = (36, 20, 20)
    cfg.tissue.voxel_size_um = (5.0,) * 3
    cfg.tissue.layers = [TissueLayerConfig(n_medium=1.39, g_override=0.8, mu_s_override_mm_inv=5.0)]
    cfg.flow.blood_g_override = 0.8
    cfg.flow.blood_mu_s_override_mm_inv = 10.0
    cfg.flow.explicit_vessels = [
        ExplicitVesselConfig(
            center_um=(0, 0, 100),
            length_um=80,
            radius_um=20,
            wall_thickness_um=5,
            peak_velocity_mm_s=-2.0,
            doppler_angle_deg=90.0,
        )
    ]
    source = build_phantom(cfg)
    ids = np.zeros(source.shape, dtype=np.uint16)
    ids[source.labels == 1] = 1011
    ids[source.labels == 200] = 13
    ids[source.labels == BLOOD_LABEL] = 704
    spec = manifest(
        {
            1011: Region(**cfg.tissue.layers[0].model_dump()),
            13: Region(dynamics="wall", n_medium=1.39, mu_s_override_mm_inv=6.75, g_override=0.8),
            704: Region(
                dynamics="blood", n_medium=1.36, mu_s_reduced_mm_inv=2.0, g_override=0.8, number_density_um3=0.004
            ),
        }
    )
    path = tmp_path / "tube.phantom.json"
    spec.save(path, ids, source.velocity_um_s * 0.001, source.dn_field)
    scene = build_phantom(imported(path))
    assert scene.region_ids == {0: 0, 1011: 1, 13: 200, 704: 201}
    np.testing.assert_array_equal(scene.labels, source.labels)
    np.testing.assert_array_equal(scene.dn_field, source.dn_field)
    np.testing.assert_allclose(scene.velocity_um_s, source.velocity_um_s, atol=2e-4)
    assert scene.velocity_um_s[0].min() < 0
    for label in (1, 200, 201):
        assert scene.materials.mu_s_um_inv[label] == pytest.approx(source.materials.mu_s_um_inv[label])
        assert scene.materials.n_medium[label] == pytest.approx(source.materials.n_medium[label])
    del spec.regions[704]
    path.write_text(spec.model_dump_json())
    with pytest.raises(ValueError, match="Unknown region"):
        build_phantom(imported(path))


def test_bent_tube_wall_containment_flux_and_midpoint_refinement(tmp_path):
    # Quarter annulus in xy. Velocity is the exact solid body rotation about (0,0).
    y, x = np.mgrid[:20, :20] * 5 + 2.5
    annulus = (np.hypot(x, y) > 40) & (np.hypot(x, y) < 70)
    labels = np.broadcast_to(annulus[None], (4, 20, 20)).astype(np.uint8)
    velocity = np.zeros((3, *labels.shape))
    velocity[0] = -y * 0.02 * labels
    velocity[1] = x * 0.02 * labels
    spec = manifest({1: Region(dynamics="blood", number_density_um3=0.01, g_override=0.8, mu_s_override_mm_inv=5.0)})
    spec.origin_xyz_um = (0.0, 0.0, 0.0)
    inlet = labels & (y[None] < 5)
    outlet = labels & (x[None] < 5)
    path = tmp_path / "bend.phantom.json"
    spec.save(path, labels, velocity, inlet=inlet, outlet=outlet)
    cfg = imported(path)
    scene = build_phantom(cfg)
    flow = VolumeFlow(scene, np.random.default_rng(12))
    pos = np.array([[55.0, 10.0, 10.0]])
    exact = np.array([55 * np.cos(0.6) - 10 * np.sin(0.6), 55 * np.sin(0.6) + 10 * np.cos(0.6), 10.0])
    coarse, _ = flow.advance(pos, 0.03, 0.0)
    flow.limit /= 2
    fine, _ = flow.advance(pos, 0.03, 0.0)
    assert np.linalg.norm(fine[0] - exact) < np.linalg.norm(coarse[0] - exact) < 0.01
    history = ParticleHistory(scene, cfg)
    points, _ = history.sample([0.0, 0.04, 0.08, 0.12])
    assert flow.contains(points.reshape(-1, 3)).all()
    assert points.shape[1] == len(scene.scatterers.dyn_amp)
    # A well-mixed 90 degree arc turns over every pi/(2 omega) seconds.
    expected = points.shape[1] * 0.12 * 20 / (np.pi / 2)
    assert history.volume.replaced == pytest.approx(expected, rel=0.2)


def test_brownian_short_lag_variance_and_anchor_independence():
    cfg = SimulationConfig()
    cfg.tissue.grid_shape = (40, 24, 28)
    cfg.flow.explicit_vessels = [
        ExplicitVesselConfig(center_um=(0.0, 0.0, 120.0), length_um=100, radius_um=34, peak_velocity_mm_s=0.0)
    ]
    cfg.flow.blood_density_um3 = 0.025
    cfg.flow.diffusion_um2_s = 10.0
    ph = build_phantom(cfg)
    times = np.array([0.0, 1e-5, 2e-5, 0.008])
    pos, delta = ParticleHistory(ph, cfg).sample(times)
    np.testing.assert_allclose(np.diff(pos, axis=0).var(axis=(1, 2)), 2 * 10 * np.diff(times), rtol=0.04)
    segmented = ParticleHistory(ph, cfg)
    a, b = segmented.sample(times[:2]), segmented.sample(times[2:])
    np.testing.assert_array_equal(np.concatenate([a[1], b[1]]), delta)


def test_offline_closed_mesh_overlap_priority(tmp_path):
    vtk = pytest.importorskip("vtk")
    files = []
    for size in [6.0, 2.0]:
        cube = vtk.vtkCubeSource()
        cube.SetBounds(-size / 2, size / 2, -size / 2, size / 2, -size / 2, size / 2)
        writer = vtk.vtkSTLWriter()
        writer.SetInputConnection(cube.GetOutputPort())
        files.append(tmp_path / f"cube_{size}.stl")
        writer.SetFileName(str(files[-1]))
        writer.Write()
    labels = voxelize_meshes((10, 10, 10), (1, 1, 1), (-5, -5, -5), [(9, files[0]), (8, files[1])])
    assert np.count_nonzero(labels == 8) == 8
    assert np.count_nonzero(labels == 9) == 6**3 - 8


def test_inlet_flux_uses_normal_component_and_zero_density(tmp_path):
    labels = np.ones((4, 5, 7), dtype=np.uint16)
    velocity = np.zeros((3, *labels.shape))
    velocity[0] = 1.0
    velocity[1] = 7.0
    inlet = np.zeros_like(labels)
    inlet[2, 1:3, 0] = 1
    velocity[0, 2, 2, 0] = 3.0
    outlet = np.zeros_like(labels)
    outlet[:, :, -1] = 1
    spec = manifest({1: Region(dynamics="blood", number_density_um3=0.0)})
    path = tmp_path / "inlet.phantom.json"
    spec.save(path, labels, velocity, inlet=inlet, outlet=outlet)
    scene = build_phantom(imported(path))
    flow = VolumeFlow(scene, np.random.default_rng(12))
    np.testing.assert_allclose(flow.weights, [0.25, 0.75])
    assert not scene.scatterers.dyn_amp.size
    assert not scene.materials.mu_s_um_inv[BLOOD_LABEL]
