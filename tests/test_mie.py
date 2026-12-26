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
