"""Fit forward-model settings from independent reference measurements."""

import numpy as np
from scipy.optimize import nnls

from octsim.config import EngineConfig, SourceConfig
from octsim.optics.spectrum import build_spectrum_grid


def _vector(values, name):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError(f"{name} must be a finite nonnegative vector")
    return a


def fit_detector(
    source: SourceConfig,
    *,
    dark: np.ndarray,
    reference_powers: np.ndarray,
    reference_only: np.ndarray,
    delays_um: np.ndarray,
    reflector: np.ndarray,
    reflector_field: float,
) -> SourceConfig:
    """Return a physical source config fitted to balanced spectra in acquisition order.

    Use dark[repeat,k], reference_only[power,repeat,k], reflector[delay,repeat,k].
    The mirror series must use the configured sample and reference powers, a
    known field magnitude at zero delay and *one-way* optical delays. Stabilize
    the phase within each repeat group. Use independent repeats without clipping.
    """
    if not source.balanced_detection:
        raise ValueError("Calibration requires balanced detector spectra")
    d = source.detector
    if not np.isfinite(reflector_field) or min(reflector_field, d.sample_power, d.reference_power) <= 0:
        raise ValueError("Known reflector field and both illumination powers must be positive")
    powers = _vector(reference_powers, "reference_powers")
    delays = _vector(delays_um, "delays_um")
    if len(np.unique(powers[powers > 0])) < 2 or len(np.unique(delays)) < 2:
        raise ValueError("Supply at least two distinct positive reference powers and two delays")

    def spectra(values, name, groups):
        a = np.asarray(values, dtype=float)
        if (
            a.ndim != len(groups) + 2
            or a.shape[:-2] != groups
            or a.shape[-1] != source.n_k
            or a.shape[-2] < 2
            or not np.isfinite(a).all()
        ):
            raise ValueError(f"{name} needs finite spectra with shape {groups} + (repeats >= 2, n_k)")
        return a

    dark = spectra(dark, "dark", ())
    refs = spectra(reference_only, "reference_only", (len(powers),))
    mirrors = spectra(reflector, "reflector", (len(delays),))
    spec = build_spectrum_grid(source)
    offset = float(dark.mean())
    read_var = float(dark.var(axis=0, ddof=1).mean())
    # Variance across repeats at each pixel excludes deterministic spectral structure.
    power = (powers[:, None] * spec.s_k).ravel()
    (shot, excess), _ = nnls(np.column_stack([power, power**2]), refs.var(axis=1, ddof=1).ravel() - read_var)

    amplitudes = []
    for delay, fringe in zip(delays, mirrors.mean(axis=1) - offset, strict=True):
        phase = 2 * delay * spec.k_rad_um + spec.disp_phase_rad
        basis = spec.s_k[:, None] * np.column_stack([np.cos(phase), np.sin(phase)])
        coeffs, _, rank, _ = np.linalg.lstsq(basis, fringe, rcond=1e-8)
        if rank != 2:
            raise ValueError("Reflector delays must give identifiable sine and cosine quadratures")
        amplitudes.append(np.linalg.norm(coeffs))
    if min(amplitudes) <= 0:
        raise ValueError("Missing reflector fringe")
    response = 2 * np.sqrt(d.sample_power * d.reference_power) * reflector_field
    slope, intercept = np.polyfit(delays * 1e-3, 20 * np.log10(np.asarray(amplitudes) / response), 1)
    if slope > 0:
        # The constrained least-squares optimum lies at zero roll-off.
        slope = 0.0
        intercept = np.mean(20 * np.log10(np.asarray(amplitudes) / response))
    gain = float(10 ** (intercept / 20))
    settings = source.model_dump()
    settings.update(detector_mode="physical", rolloff_db_per_mm=-slope, rin_level=np.sqrt(excess) / gain)
    settings["detector"].update(
        gain=gain,
        offset=offset,
        read_noise_std=np.sqrt(read_var),
        shot_variance_per_power=shot,
    )
    return SourceConfig.model_validate(settings)


def fit_scattering_gains(
    engine: EngineConfig,
    *,
    dilute_ss_power: np.ndarray,
    dilute_measured: np.ndarray,
    slab_ss_power: np.ndarray,
    slab_ms_power: np.ndarray,
    slab_measured: np.ndarray,
) -> EngineConfig:
    """Constrain SS on dilute beads before fitting MS on a series of turbid slabs.

    Use matched, noise-subtracted ensemble powers with interface reflections
    excluded. Simulate the component powers at unit gains. Only use independent
    speckle ensembles with negligible mean coherent cross term. A single total
    intensity measurement cannot identify both gains.
    """

    def power_gain(model, observed):
        if not len(model) or model.shape != observed.shape or not np.any(model):
            raise ValueError("Use paired measurements with nonzero model power")
        ratio = float(model @ observed / (model @ model))
        if ratio <= 0 or not np.isfinite(ratio):
            raise ValueError("Insufficient signal to determine a positive field gain")
        return ratio

    ss = power_gain(_vector(dilute_ss_power, "dilute_ss_power"), _vector(dilute_measured, "dilute_measured"))
    slab_ss = _vector(slab_ss_power, "slab_ss_power")
    slab_ms = _vector(slab_ms_power, "slab_ms_power")
    observed = _vector(slab_measured, "slab_measured")
    if len(observed) < 2 or slab_ss.shape != observed.shape:
        raise ValueError("Supply a matched series of at least two turbid slabs")
    ms = power_gain(slab_ms, observed - ss * slab_ss)
    return EngineConfig.model_validate(
        {
            **engine.model_dump(),
            "ss_field_gain": np.sqrt(ss),
            "ms_field_gain": np.sqrt(ms),
        }
    )
