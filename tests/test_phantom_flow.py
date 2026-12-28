"""Tests for 3D GRF heterogeneity, vascular trees, periodic advection, and .swc/.json/volume import."""

from __future__ import annotations

import json
import math

import numpy as np

from octsim.config import get_preset
from octsim.phantom import (
    BLOOD_LABEL,
    advance_dynamic_particles,
    build_phantom,
    generate_grf_3d,
    generate_vascular_tree,
    load_centerline_json,
    load_centerline_swc,
)
from octsim.phantom.scene import build_phantom_preview


def test_preview_matches_full_scene_without_particle_cloud():
    cfg = get_preset("doppler_tilted_vessels")
    preview = build_phantom_preview(cfg)
    scene = build_phantom(cfg)
    assert not hasattr(preview, "scatterers")
    assert scene.scatterers.static_pos_um.size > 0
    for name in ("labels", "velocity_um_s", "heterogeneity", "dn_field"):
        np.testing.assert_array_equal(getattr(preview, name), getattr(scene, name))
    np.testing.assert_array_equal(preview.materials.mu_s_um_inv, scene.materials.mu_s_um_inv)


def test_grf_heterogeneity_statistics():
    rng = np.random.default_rng(7)
    field = generate_grf_3d((48, 32, 64), (5.0, 5.0, 5.0), 15.0, rng)
    assert field.shape == (48, 32, 64)
    assert abs(float(np.mean(field))) < 0.25
    assert 0.8 < float(np.std(field)) < 1.2


def test_periodic_particle_advection_no_pileup():
    cfg = get_preset("doppler_tilted_vessels")
    ph = build_phantom(cfg)
    cloud = ph.scatterers
    n0 = cloud.dyn_pos0_um.shape[0]
    assert n0 > 0

    # Advance 5000 steps worth of time (125 ms) — far beyond segment length!
    pos_late, vel_late = advance_dynamic_particles(cloud, t_s=0.125, diffusion_um2_s=0.0)
    assert pos_late.shape == (n0, 3)
    assert np.all(np.isfinite(pos_late))
    # Every particle must remain inside its segment's axial bounds [0, L]
    for i in range(n0):
        sidx = cloud.dyn_seg_idx[i]
        p0 = cloud.seg_p0_um[sidx]
        u = cloud.seg_dir[sidx]
        proj = float(np.dot(pos_late[i] - p0, u))
        assert -1e-6 <= proj <= cloud.seg_len_um[sidx] + 1e-6
    # Mean axial position should remain centered near L/2 (no wall pile-up)
    proj_all = []
    for i in range(n0):
        sidx = cloud.dyn_seg_idx[i]
        proj_all.append(float(np.dot(pos_late[i] - cloud.seg_p0_um[sidx], cloud.seg_dir[sidx])) / cloud.seg_len_um[sidx])
    assert 0.35 < float(np.mean(proj_all)) < 0.65
    assert vel_late.shape == (n0, 3)


def test_vascular_tree_murray_flow_conservation():
    cfg = get_preset("vascular_tree_3d_cscan")
    cfg.flow.tree.tortuosity = 0.0
    cfg.flow.tree.max_depth = 1
    rng = np.random.default_rng(11)
    segs = generate_vascular_tree(cfg.flow.tree, (-400.0, -300.0, 80.0), (400.0, 300.0, 600.0), rng)
    assert len(segs) == 3  # root + 2 daughters
    q_root = segs[0].radius_um**2 * segs[0].v_peak_um_s
    q_l = segs[1].radius_um**2 * segs[1].v_peak_um_s
    q_r = segs[2].radius_um**2 * segs[2].v_peak_um_s
    assert abs((q_l + q_r) - q_root) / q_root < 1e-3
    m = cfg.flow.tree.murray_exponent
    assert abs((segs[1].radius_um**m + segs[2].radius_um**m) - segs[0].radius_um**m) / (segs[0].radius_um**m) < 1e-3


def test_swc_json_and_labeled_volume_importers(tmp_path):
    # SWC test
    swc_path = tmp_path / "tree.swc"
    swc_path.write_text(
        "# sample vascular tree\n"
        "1 0 -100 0 250 30 -1\n"
        "2 0 100 0 300 30 1\n"
        "3 0 250 80 340 22 2\n",
        encoding="utf-8",
    )
    segs_swc = load_centerline_swc(swc_path, default_peak_velocity_mm_s=5.0)
    assert len(segs_swc) == 2
    assert math.isclose(segs_swc[0].radius_um, 30.0)
    assert segs_swc[0].v_peak_um_s > segs_swc[1].v_peak_um_s

    # JSON test
    json_path = tmp_path / "tree.json"
    json_path.write_text(
        json.dumps(
            {
                "segments": [
                    {"p0": [-100, -50, 200], "p1": [100, 50, 280], "radius": 25.0, "v_mm_s": 6.0},
                ]
            }
        ),
        encoding="utf-8",
    )
    segs_json = load_centerline_json(json_path)
    assert len(segs_json) == 1
    assert math.isclose(segs_json[0].v_peak_um_s, 6000.0)

    # Labeled 3D volume test
    vol = np.zeros((40, 20, 40), dtype=np.uint8)
    vol[10:35, :, :] = 1
    vol[18:24, 8:12, 15:25] = 5  # blood
    vol_path = tmp_path / "phantom.npy"
    np.save(vol_path, vol)

    vel = np.zeros((3, 40, 20, 40), dtype=np.float32)
    vel[2, 18:24, 8:12, 15:25] = 3.0  # mm/s downward
    vel_path = tmp_path / "vel.npy"
    np.save(vel_path, vel)

    cfg = get_preset("doppler_tilted_vessels")
    cfg.tissue.grid_shape = (40, 20, 40)
    cfg.flow.explicit_vessels = []
    cfg.flow.external.enabled = True
    cfg.flow.external.kind = "labeled_volume"
    cfg.flow.external.path = str(vol_path)
    cfg.flow.external.velocity_path = str(vel_path)
    ph = build_phantom(cfg)
    assert ph.shape == (40, 20, 40)
    assert np.sum(ph.labels == BLOOD_LABEL) == int(np.sum(vol == 5))
    assert np.max(ph.velocity_um_s[2]) == 3000.0


def test_stochastic_and_tree_vessels_never_overlap():
    from octsim.phantom.vessels import generate_stochastic_vessels, segment_distance_3d

    # Stochastic vessels (including layered_depth mode) must never overlap in 3D
    cfg_s = get_preset("stochastic_microvasculature")
    cfg_s.flow.stochastic.location_dist = "layered_depth"
    cfg_s.flow.stochastic.n_vessels = 10
    rng_s = np.random.default_rng(123)
    segs_s = generate_stochastic_vessels(
        cfg_s.flow.stochastic, (-550.0, -180.0, 80.0), (550.0, 180.0, 710.0), rng_s
    )
    assert len(segs_s) >= 2
    for i in range(len(segs_s)):
        for j in range(i + 1, len(segs_s)):
            d = segment_distance_3d(segs_s[i].p0_um, segs_s[i].p1_um, segs_s[j].p0_um, segs_s[j].p1_um)
            min_ok = segs_s[i].radius_um + segs_s[i].wall_um + segs_s[j].radius_um + segs_s[j].wall_um
            assert d >= min_ok - 1e-6, f"Stochastic vessels {i} and {j} overlap: d={d:.2f} < {min_ok:.2f}"

    # Branching vascular tree: non-adjacent segments must never overlap
    cfg_t = get_preset("vascular_tree_3d_cscan")
    cfg_t.flow.tree.max_depth = 3
    rng_t = np.random.default_rng(7)
    segs_t = generate_vascular_tree(
        cfg_t.flow.tree, (-450.0, -320.0, 80.0), (450.0, 320.0, 600.0), rng_t
    )
    assert len(segs_t) >= 6
    for i in range(len(segs_t)):
        for j in range(i + 1, len(segs_t)):
            # Skip segments that share a junction vertex (parent-child or sibling root junction)
            shared_vertex = (
                np.linalg.norm(segs_t[i].p0_um - segs_t[j].p0_um) < 1e-3
                or np.linalg.norm(segs_t[i].p1_um - segs_t[j].p0_um) < 1e-3
                or np.linalg.norm(segs_t[i].p0_um - segs_t[j].p1_um) < 1e-3
                or np.linalg.norm(segs_t[i].p1_um - segs_t[j].p1_um) < 1e-3
            )
            if shared_vertex:
                continue
            d = segment_distance_3d(segs_t[i].p0_um, segs_t[i].p1_um, segs_t[j].p0_um, segs_t[j].p1_um)
            min_ok = segs_t[i].radius_um + segs_t[i].wall_um + segs_t[j].radius_um + segs_t[j].wall_um
            assert d >= min_ok - 1e-6, f"Tree segments {i} and {j} overlap: d={d:.2f} < {min_ok:.2f}"


def test_particle_limits_preserve_expected_diffuse_power(tmp_path):
    from octsim.config import ExplicitVesselConfig, SimulationConfig, TissueLayerConfig

    cfg = SimulationConfig()
    cfg.engine.max_static_particles = cfg.engine.max_dynamic_particles = 1000
    cfg.tissue.layers = [
        TissueLayerConfig(number_density_um3=0.01, mu_s_override_mm_inv=4, g_override=0.7)
    ]
    cfg.tissue.grid_shape = (40, 24, 28)
    cfg.tissue.voxel_size_um = (5., 5., 5.)
    cfg.tissue.surface_roughness_um = cfg.tissue.heterogeneity_level = cfg.tissue.ri_fluctuation_std = 0
    cfg.flow.blood_density_um3 = 0.02
    cfg.flow.blood_mu_s_override_mm_inv = 6.
    cfg.flow.blood_g_override = 0.8
    cfg.flow.explicit_vessels = [
        ExplicitVesselConfig(center_um=(0, 0, 120), length_um=80, radius_um=22, wall_thickness_um=0)
    ]
    scene = build_phantom(cfg)
    cloud = scene.scatterers
    assert len(cloud.static_amp) <= 1000
    assert len(cloud.dyn_amp) == 1000
    static_mass = np.count_nonzero(scene.labels == 1) * 125 * 0.01
    dynamic_mass = math.pi * 22**2 * 80 * 0.02
    assert abs(np.sum(cloud.static_amp**2) / static_mass - 1) < 0.10
    assert abs(np.sum(cloud.dyn_amp**2) / dynamic_mass - 1) < 0.06
    cfg.flow.blood_density_um3 = 0.
    assert build_phantom(cfg).scatterers.dyn_amp.size == 0

    labels = np.full((12, 12, 12), cfg.flow.external.blood_label, dtype=np.uint8)
    np.save(tmp_path / "labels.npy", labels)
    cfg.flow.external.enabled = True
    cfg.flow.external.kind = "labeled_volume"
    cfg.flow.external.path = str(tmp_path / "labels.npy")
    assert build_phantom(cfg).scatterers.dyn_amp.size == 0
    cfg.flow.blood_density_um3 = 0.02
    vox = build_phantom(cfg).scatterers
    assert len(vox.dyn_amp) == 1000
    assert abs(np.sum(vox.dyn_amp**2) / (labels.size * 125 * 0.02) - 1) < 0.06
