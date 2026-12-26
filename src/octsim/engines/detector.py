"""OCT interferometer and detector model: S(k), dispersion, roll-off, balanced detection, and noise."""

from __future__ import annotations

import numpy as np

from octsim.config.schema import SourceConfig
from octsim.optics.spectrum import SpectrumGrid


def apply_detector_model(
    e_sample: np.ndarray,
    spec: SpectrumGrid,
    source_cfg: SourceConfig,
    phase_jitter_rad: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Convert complex sample field E_s(k, x) into a realistic raw OCT interferogram I(k, x).

    Applies:
      - Chromatic dispersion phase mismatch exp(-1j * Phi_disp(k))
      - Optional per-A-line SS-OCT k-clock phase jitter exp(1j * dphi_clk)
      - Source spectral envelope S(k)
      - Balanced or unbalanced reference-arm interference
      - Physically scaled shot noise, relative intensity noise (RIN), and thermal/readout noise
    """
    if rng is None:
        rng = np.random.default_rng(0)

    e = e_sample.astype(np.complex128, copy=True)  # shape (N_k, N_x)

    if np.any(spec.disp_phase_rad != 0.0):
        e *= np.exp(-1j * spec.disp_phase_rad)[:, None]

    if phase_jitter_rad is not None and np.any(phase_jitter_rad != 0.0):
        e *= np.exp(1j * phase_jitter_rad)[None, :]

    sqrt_sk = np.sqrt(spec.s_k)[:, None]
    e_src = e * sqrt_sk

    mean_amp = float(np.mean(np.abs(e_src)))
    ref_amp = max(source_cfg.ref_power_ratio * mean_amp, 1e-12)
    e_ref = ref_amp * sqrt_sk

    if source_cfg.balanced_detection:
        # Ideal balanced detector cancels DC and autocorrelation: I = |Er+Es|^2 - |Er-Es|^2 = 4 Re(Er* Es)
        p_plus = np.abs(e_ref + e_src) ** 2
        p_minus = np.abs(e_ref - e_src) ** 2
        interferogram = p_plus - p_minus
    else:
        # Unbalanced single-port spectrometer retains DC + sample autocorrelation
        interferogram = np.abs(e_ref + e_src) ** 2

    # Noise scaled to target SNR (in dB) relative to RMS fringe signal
    if source_cfg.snr_db < 115.0:
        fringe = 4.0 * np.real(np.conj(e_ref) * e_src)
        sig_rms = float(np.sqrt(np.mean(fringe**2)))
        if sig_rms <= 0.0:
            sig_rms = float(np.mean(e_ref**2)) * 1e-3
        total_noise_std = sig_rms / (10.0 ** (source_cfg.snr_db / 20.0))

        # Split noise budget physically: thermal (white) + shot (~sqrt(S(k)))
        shot_std = total_noise_std * 0.7071 * (sqrt_sk / max(float(np.mean(sqrt_sk)), 1e-12))
        thermal_std = total_noise_std * 0.7071
        noise = rng.normal(0.0, shot_std, size=interferogram.shape) + rng.normal(
            0.0, thermal_std, size=interferogram.shape
        )
        if source_cfg.rin_level > 0.0:
            # Common-mode RIN fluctuates with instantaneous reference intensity
            rin = rng.normal(0.0, source_cfg.rin_level * ref_amp * ref_amp, size=interferogram.shape) * spec.s_k[:, None]
            noise = noise + rin
        interferogram = interferogram + noise

    return interferogram.astype(np.float32)
