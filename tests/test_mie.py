"""Tests for pure-Python Mie scattering, TT phase function fitting, sampling, and caching."""

from __future__ import annotations

import math

import numpy as np

from octsim.optics.mie import (
    compute_mie_properties,
    fit_tt_phase_function,
    hg_tt_params,
    tt_pdf_sr,
    tt_sample_cos_theta,
)


def test_mie_efficiencies_and_cache(tmp_path, monkeypatch):
    import octsim.optics.mie as mie_mod

    monkeypatch.setattr(mie_mod, "CACHE_DIR", tmp_path)
    wl = np.linspace(1.25, 1.35, 5)
    p1 = compute_mie_properties(
        diameter_um=2.0, n_particle=1.52, n_medium=1.38, number_density_um3=2e-4, wavelengths_um=wl, use_cache=True
    )
    assert p1.q_sca.shape == (5,)
    assert np.all(p1.q_sca > 0.0)
    assert np.all((p1.g > 0.0) & (p1.g < 1.0))
    assert np.all(p1.mu_s_um_inv > 0.0)
    assert np.mean(p1.fit_log_rmse) < 0.50
    assert any(tmp_path.glob("*.npz"))

    # Second call hits disk cache and returns identical values
    p2 = compute_mie_properties(
        diameter_um=2.0, n_particle=1.52, n_medium=1.38, number_density_um3=2e-4, wavelengths_um=wl, use_cache=True
    )
    np.testing.assert_allclose(p1.q_sca, p2.q_sca)
    np.testing.assert_allclose(p1.tt_params, p2.tt_params)


def test_tt_pdf_normalization_and_sampler():
    # Henyey-Greenstein special case (alpha -> 0)
    g = 0.75
    params = hg_tt_params(g)
    mu = np.linspace(-1.0, 1.0, 2001)
    vals = np.array([tt_pdf_sr(float(m), *params) for m in mu])
    integral = float(np.trapezoid(vals, mu) * 2.0 * math.pi)
    assert abs(integral - 1.0) < 1e-2

    rng = np.random.default_rng(123)
    samples = np.array([tt_sample_cos_theta(rng.random(), rng.random(), *params) for _ in range(20_000)])
    assert abs(float(np.mean(samples)) - g) < 0.02

    # General Two-Term Gegenbauer normalization
    tt_general = (0.8, 0.4, 1.2, 0.6, 0.92)
    vals2 = np.array([tt_pdf_sr(float(m), *tt_general) for m in mu])
    integral2 = float(np.trapezoid(vals2, mu) * 2.0 * math.pi)
    assert abs(integral2 - 1.0) < 2e-2


def test_tt_fit_recovers_synthetic_curve():
    mu = np.linspace(-1.0, 1.0, 361)
    target = np.array([tt_pdf_sr(float(m), 0.72, 0.35, 1.0, 0.5, 0.94) for m in mu])
    fitted, rmse = fit_tt_phase_function(mu, target, g_hint=0.7)
    assert rmse < 0.08
    assert 0.5 < fitted.gf < 0.95


def test_efficiencies_use_absolute_particle_index_and_cache_grid(tmp_path, monkeypatch):
    import miepython

    import octsim.optics.mie as mie

    monkeypatch.setattr(mie, "CACHE_DIR", tmp_path)
    for mid in (1.29, 1.31):
        wavelengths = np.array([1.25, mid, 1.35])
        props = compute_mie_properties(0.8, 1.52, 1.38, 3e-3, wavelengths)
        # Independent relative-index API. The surrounding medium enters exactly once.
        expected = miepython.efficiencies_mx(1.52 / 1.38, math.pi * 0.8 * 1.38 / mid)
        np.testing.assert_allclose([props.q_ext[1], props.q_sca[1], props.q_back[1], props.g[1]], expected)
        assert math.isclose(props.mu_s_um_inv[1], expected[1] * math.pi * 0.4**2 * 3e-3)
    assert len(list(tmp_path.glob("*.npz"))) == 2


def test_negative_exponent_matches_analytic_density_and_samples():
    # Fitting allows negative Gegenbauer exponents. Both normalization terms
    # change sign together and the lobe must retain its anisotropy.
    g, a = 0.83, -0.35
    params = (g, 0., a, 0., 1.)
    mu = np.linspace(-1., 1., 4097)
    pdf = np.array([tt_pdf_sr(float(m), *params) for m in mu])
    assert pdf[-1] > 10 * pdf[0]
    np.testing.assert_allclose(np.trapezoid(pdf, mu) * 2 * math.pi, 1., atol=1e-5)
    samples = [tt_sample_cos_theta(0.5, (i + 0.5)/4096, *params) for i in range(4096)]
    np.testing.assert_allclose(np.mean(samples), np.trapezoid(mu * pdf, mu) * 2 * math.pi, atol=1e-5)
