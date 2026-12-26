"""Optical physics: Mie scattering, TT phase functions, spectra, and Gaussian beams."""

from octsim.optics.beam import (
    beam_waist_at_z,
    confocal_coupling_weight,
    gaussian_launch_direction,
    generate_stratified_pupil_offsets,
    gouy_phase,
)
from octsim.optics.mie import (
    MieProperties,
    TTParams,
    compute_mie_properties,
    fit_tt_phase_function,
    hg_tt_params,
    tt_pdf_sr,
    tt_sample_cos_theta,
)
from octsim.optics.spectrum import (
    SpectrumGrid,
    build_spectrum_grid,
    dispersion_phase,
    rolloff_amplitude,
)

__all__ = [
    "MieProperties",
    "SpectrumGrid",
    "TTParams",
    "beam_waist_at_z",
    "build_spectrum_grid",
    "compute_mie_properties",
    "confocal_coupling_weight",
    "dispersion_phase",
    "fit_tt_phase_function",
    "gaussian_launch_direction",
    "generate_stratified_pupil_offsets",
    "gouy_phase",
    "hg_tt_params",
    "rolloff_amplitude",
    "tt_pdf_sr",
    "tt_sample_cos_theta",
]
