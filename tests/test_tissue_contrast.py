"""Optical standards and image-level regression for the shipped tissue presets."""

from pathlib import Path

import numpy as np
import pytest

from octsim.config import SimulationConfig, TissueLayerConfig, get_preset, list_presets
from octsim.engines import FullWaveMCEngine
from octsim.recon import reconstruct_oct


def test_unresolved_roughness_reduces_only_coherent_reflection():
    cfg = SimulationConfig()
    cfg.optics.n_alines = 1
    cfg.optics.surface_z_um = cfg.optics.focal_depth_um = 20.0
    cfg.source.n_k = 64
    cfg.source.rolloff_db_per_mm = 0.0
    cfg.tissue.grid_shape = (40, 16, 16)
    cfg.tissue.voxel_size_um = (5.0,) * 3
    cfg.tissue.surface_roughness_um = cfg.tissue.ri_fluctuation_std = 0.0
    cfg.tissue.layers = [
        TissueLayerConfig(n_medium=1.4, number_density_um3=0.003, g_override=0.7, mu_s_override_mm_inv=17.0)
    ]
    cfg.engine.separate_ss_ms = True
    cfg.engine.n_photons_per_aline = 1024
    engine = FullWaveMCEngine(cfg)
    cfg.engine.include_fresnel_interfaces = False
    diffuse = engine.run()
    cfg.engine.include_fresnel_interfaces = True
    smooth = engine.run()
    cfg.tissue.interface_rms_um = 0.12
    rough = engine.run()
    k = smooth.spectrum.k_rad_um
    n = cfg.tissue.n_background
    mirror = (n - 1.4) / (n + 1.4) * np.exp(-2j * k * n * 20.0)
    expected = mirror * np.exp(-2 * (k * n * cfg.tissue.interface_rms_um) ** 2)
    np.testing.assert_allclose((smooth.e_ss - diffuse.e_ss)[0, :, 0], mirror, rtol=1e-6)
    np.testing.assert_allclose((rough.e_ss - diffuse.e_ss)[0, :, 0], expected, rtol=1e-6)
    assert np.linalg.norm(diffuse.e_ms) > 0
    np.testing.assert_array_equal(rough.e_ms, diffuse.e_ms)
    np.testing.assert_array_equal(smooth.e_ms, diffuse.e_ms)


@pytest.mark.parametrize("name", list_presets())
def test_tissue_presets_match_yaml(name):
    cfg = get_preset(name)
    saved = SimulationConfig.from_yaml(Path(__file__).parents[1] / "configs" / f"{name}.yaml")
    for model in (cfg, saved):
        assert not model.engine.include_fresnel_interfaces
        assert model.tissue.interface_rms_um == 0.0
        assert model.engine.ss_field_gain == model.engine.ms_field_gain == 1.0


def test_undulating_layers_share_contiguous_boundaries():
    from octsim.phantom.tissue import build_layered_tissue

    cfg = get_preset("doppler_tilted_vessels")
    cfg.tissue.layers[0].thickness_um = 65.0
    cfg.tissue.layers.insert(1, TissueLayerConfig(thickness_um=40.0))
    labels, *_ = build_layered_tissue(cfg.tissue, cfg.optics.surface_z_um, np.random.default_rng(42))
    assert np.all(labels[0] == 0)
    assert np.all(labels[-1] == 3)
    # Every column crosses each boundary exactly once, with no background
    # pockets or inverted interfaces between the three connected layers.
    steps = np.diff(labels.astype(int), axis=0)
    assert np.all((steps == 0) | (steps == 1))
    assert (labels == 1).sum(axis=0).std() > 0


@pytest.mark.parametrize("radius_um", [20.0, 40.0])
@pytest.mark.parametrize(("extra_absorption", "extra_scattering"), [(3.0, 0.0), (0.0, 3.0), (2.0, 4.0)])
def test_tube_shadow_obeys_two_way_beer_lambert(radius_um, extra_absorption, extra_scattering):
    """Isolate an on-axis point behind a transverse tube in the ballistic limit."""
    from octsim.config import ExplicitVesselConfig
    from octsim.phantom import BLOOD_LABEL

    cfg = get_preset("doppler_tilted_vessels")
    cfg.optics.n_y = cfg.optics.n_alines = 1
    cfg.source.detector_mode = "physical"
    cfg.source.rolloff_db_per_mm = 0.0
    cfg.optics.surface_z_um = 20.0
    cfg.optics.focal_depth_um = 280.0
    cfg.tissue.grid_shape = (72, 24, 32)
    cfg.tissue.voxel_size_um = (5.0,) * 3
    cfg.tissue.surface_roughness_um = cfg.tissue.heterogeneity_level = cfg.tissue.ri_fluctuation_std = 0.0
    cfg.tissue.layers = [
        TissueLayerConfig(
            thickness_um=350.0,
            n_medium=1.38,
            number_density_um3=0.002,
            mu_a_mm_inv=0.1,
            mu_s_override_mm_inv=3.0,
            g_override=0.8,
        )
    ]
    cfg.flow.explicit_vessels = [
        ExplicitVesselConfig(
            center_um=(0.0, 0.0, 150.0),
            length_um=100.0,
            radius_um=radius_um,
            wall_thickness_um=0.0,
            doppler_angle_deg=90.0,
            azimuth_deg=90.0,
        )
    ]
    cfg.engine.max_scattering_order = 1
    # Isolate the marker. The measured extinction override remains in the
    # transport table even when no explicit blood particles are scored.
    cfg.flow.blood_density_um3 = 0.0
    cfg.flow.blood_n_medium = 1.38
    cfg.flow.blood_mu_a_mm_inv = 0.1
    cfg.flow.blood_mu_s_override_mm_inv = 3.0
    engine = FullWaveMCEngine(cfg)
    ph = engine.phantom
    assert np.count_nonzero(ph.labels[:, 12, 16] == BLOOD_LABEL) * 5.0 == 2 * radius_um
    ph.scatterers.static_pos_um = np.array([[0.0, 0.0, 280.0]])
    ph.scatterers.static_amp = np.ones(1)
    reference = engine.run()
    ph.materials.mu_a_um_inv[BLOOD_LABEL] += extra_absorption * 1e-3
    ph.materials.mu_s_um_inv[BLOOD_LABEL] += extra_scattering * 1e-3
    through = engine.run()
    chord_mm = 2 * radius_um * 1e-3
    # Field loses half the intensity exponent per leg. Test the reconstructed
    # linear amplitude before the display's per-volume dB normalization.
    expected = np.exp(-(extra_absorption + extra_scattering) * chord_mm)
    np.testing.assert_allclose(through.e_sample / reference.e_sample, expected, rtol=2e-6, atol=1e-7)

    def peak(out):
        field, _, _ = reconstruct_oct(out.interferogram, cfg.source, cfg.recon)
        return np.max(abs(field))

    assert peak(through) / peak(reference) == pytest.approx(expected, rel=2e-6)
    # A bulk index change still shifts the phase without adding a specular echo.
    ph.materials.n_medium[BLOOD_LABEL] -= 0.02
    shifted = engine.run()
    ratio = shifted.e_sample[0, :, 0] / through.e_sample[0, :, 0]
    np.testing.assert_allclose(ratio, np.exp(2j * through.spectrum.k_rad_um * 0.02 * 2 * radius_um), atol=1e-6)
