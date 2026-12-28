"""Regression checks for the common-random-number resolution protocol."""

import numpy as np
import pytest

from octsim.phantom.scene import build_phantom
from octsim.validation import SPACINGS, paired_errors, resample, slab_config, summarize


def test_resampling_preserves_realization_and_physical_extent():
    cfg = slab_config(103)
    cloud = build_phantom(cfg).scatterers
    for pitch in SPACINGS:
        scene = resample(cfg, cloud, pitch)
        assert scene.scatterers is cloud
        assert (scene.x_min_um, scene.x_max_um, scene.y_min_um, scene.y_max_um, scene.z_max_um) == (
            -60,
            60,
            -40,
            40,
            220,
        )
        z = (np.arange(scene.shape[0]) + 0.5) * pitch
        np.testing.assert_array_equal(scene.labels[:, 0, 0], (z >= 20).astype(int) + (z >= 100))
        assert scene.dn_field.std() > 0
        assert not np.any(scene.dn_field[z < 20])


def test_convergence_requires_power_phase_and_precision():
    a = np.array([1 + 1j, -0.5j])
    assert paired_errors(2 * a, a) == pytest.approx((20 * np.log10(2), 0))
    assert paired_errors(-a, a) == pytest.approx((0, 2))
    assert summarize([(0.1, 0.001)] * 3)["passed"]
    assert not summarize([(0.51, 0.001)] * 3)["passed"]
    assert not summarize([(0.1, 0.021)] * 3)["passed"]
    assert not summarize([(0.1, 0.001), (0.1, 0.03), (0.1, 0.001)])["passed"]
