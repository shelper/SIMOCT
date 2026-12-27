"""Optical physics: Mie scattering, TT phase functions, spectra, and Gaussian beams.

Heavy submodules (``beam``, ``mie`` which import Numba / miepython / SciPy) are loaded
lazily via PEP 562 ``__getattr__`` so lightweight callers like ``octsim.optics.spectrum``
and the GUI startup path pay zero JIT/scientific import overhead.
"""

from __future__ import annotations

_EXPORTS = {
    "beam_waist_at_z": "octsim.optics.beam",
    "confocal_coupling_weight": "octsim.optics.beam",
    "gaussian_launch_direction": "octsim.optics.beam",
    "generate_stratified_pupil_offsets": "octsim.optics.beam",
    "gouy_phase": "octsim.optics.beam",
    "MieProperties": "octsim.optics.mie",
    "TTParams": "octsim.optics.mie",
    "compute_mie_properties": "octsim.optics.mie",
    "fit_tt_phase_function": "octsim.optics.mie",
    "hg_tt_params": "octsim.optics.mie",
    "tt_pdf_sr": "octsim.optics.mie",
    "tt_sample_cos_theta": "octsim.optics.mie",
    "SpectrumGrid": "octsim.optics.spectrum",
    "build_spectrum_grid": "octsim.optics.spectrum",
    "dispersion_phase": "octsim.optics.spectrum",
    "rolloff_amplitude": "octsim.optics.spectrum",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    mod = importlib.import_module(mod_name)
    return getattr(mod, name)
