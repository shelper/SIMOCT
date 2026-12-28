"""Hybrid OCT engine with explicit single scatterers and free-path Monte Carlo.

Both passes share the acquisition reference plane, angular acceptance, optical
properties and coherent spectral accumulator. The multiple-scattering estimator
uses common photon streams across A-lines and a ballistic connection to the pupil.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numba
import numpy as np
from numba import njit, prange

from octsim.config.schema import SimulationConfig
from octsim.engines.detector import apply_detector_model
from octsim.engines.spatial_hash import CSRParticleHash, build_csr_hash
from octsim.engines.transport import ESCAPED, TRUNCATED, collection_probability, trace_leg
from octsim.motion.artifacts import MotionTrajectory, generate_motion_trajectory
from octsim.optics.beam import (
    beam_waist_at_z,
    confocal_coupling_weight,
    gaussian_launch_direction,
    generate_stratified_pupil_offsets,
    gouy_phase,
)
from octsim.optics.mie import tt_sample_cos_theta
from octsim.optics.spectrum import SpectrumGrid, build_spectrum_grid
from octsim.phantom.scene import Phantom3D, advance_dynamic_particles, build_phantom

ProgressCallback = Callable[[float, str], None]

_JIT_WARMED = False


@dataclass
class EngineOutput:
    """Raw simulated spectral data for one or more B-scans."""

    e_sample: np.ndarray        # complex64 (N_bscan, N_k, N_x)
    interferogram: np.ndarray   # float32   (N_bscan, N_k, N_x)
    e_ss: np.ndarray | None     # complex64 (N_bscan, N_k, N_x) if separate_ss_ms
    e_ms: np.ndarray | None     # complex64 (N_bscan, N_k, N_x) if separate_ss_ms
    spectrum: SpectrumGrid
    trajectory: MotionTrajectory
    elapsed_s: float


@njit(cache=True)
def _rng_next(state: np.uint64) -> tuple[np.uint64, float]:
    """Fast SplitMix64 thread-safe PRNG returning (new_state, uniform in (0, 1))."""
    s = state + np.uint64(0x9E3779B97F4A7C15)
    z = s
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    # Top 53 bits -> float64 in (0, 1)
    u = (float(z >> np.uint64(11)) + 0.5) * (1.0 / 9007199254740992.0)
    return s, u


@njit(cache=True)
def _accumulate_phasor(
    out_re: np.ndarray,
    out_im: np.ndarray,
    amp: float,
    opl: float,
    phi_g: float,
    k_axis: np.ndarray,
    k0: float,
    dk: float,
    is_k_linear: bool,
    rolloff_factor: float,
) -> None:
    """Accumulate amp * exp(-1j * (k * opl + phi_g)) exactly across all wavenumbers."""
    n_k = k_axis.shape[0]
    w_amp = amp * rolloff_factor
    if w_amp == 0.0:
        return
    if is_k_linear:
        p0 = k_axis[0] * opl + phi_g
        dp = dk * opl
        z_re = math.cos(p0)
        z_im = -math.sin(p0)
        s_re = math.cos(dp)
        s_im = -math.sin(dp)
        for m in range(n_k):
            out_re[m] += w_amp * z_re
            out_im[m] += w_amp * z_im
            nr = z_re * s_re - z_im * s_im
            ni = z_re * s_im + z_im * s_re
            z_re = nr
            z_im = ni
            # Periodic re-normalization prevents floating-point drift on long spectra
            if (m & 127) == 127:
                inv = 1.0 / math.sqrt(z_re * z_re + z_im * z_im)
                z_re *= inv
                z_im *= inv
    else:
        for m in range(n_k):
            ph = k_axis[m] * opl + phi_g
            out_re[m] += w_amp * math.cos(ph)
            out_im[m] += w_amp * (-math.sin(ph))


@njit(cache=True)
def _rolloff_scalar(opl_half: float, rolloff_db_per_mm: float) -> float:
    if rolloff_db_per_mm <= 0.0:
        return 1.0
    return 10.0 ** (-rolloff_db_per_mm * (abs(opl_half) * 1e-3) / 20.0)


def _return_path_attenuation(
    x0, y0, z0, ux, uy, uz, dist_max, labels, n_med, dn, mu_a, mu_s, dz, dy, dx, x_min, y_min
):
    """Evaluate a single detector connection outside the parallel kernel."""
    _, opl, att, status = trace_leg(
        x0, y0, z0, ux, uy, uz, dist_max, math.inf, labels, n_med, dn, mu_a, mu_s, dz, dy, dx, x_min, y_min
    )
    if status == TRUNCATED:
        raise RuntimeError("Return path exceeded the grid crossing bound")
    return att, opl


@njit(cache=True)
def _spin_direction(
    ux: float,
    uy: float,
    uz: float,
    cost: float,
    phi: float,
) -> tuple[float, float, float]:
    """Rotate unit vector (ux, uy, uz) by polar cos(theta)=cost and azimuth phi."""
    sint = math.sqrt(max(0.0, 1.0 - cost * cost))
    cosp = math.cos(phi)
    sinp = math.sin(phi)
    if 1.0 - abs(uz) < 1e-10:
        sign_z = 1.0 if uz >= 0.0 else -1.0
        nx = sint * cosp
        ny = sint * sinp
        nz = cost * sign_z
    else:
        denom = math.sqrt(max(1.0 - uz * uz, 1e-12))
        nx = sint * (ux * uz * cosp - uy * sinp) / denom + ux * cost
        ny = sint * (uy * uz * cosp + ux * sinp) / denom + uy * cost
        nz = -sint * cosp * denom + uz * cost
    inv = 1.0 / math.sqrt(max(nx * nx + ny * ny + nz * nz, 1e-15))
    return nx * inv, ny * inv, nz * inv


@njit(cache=True)
def _ss_beam_weight(d2, z, focus, waist, rayleigh):
    w = beam_waist_at_z(z, focus, waist, rayleigh)
    if d2 > (2.2 * w) ** 2:
        return 0.0
    return (waist / w) ** 2 * math.exp(-2.0 * d2 / (w * w))


@njit(parallel=True, cache=True)
def _trace_bscan_kernel(
    # Beam & scan coordinates
    det_x_arr: np.ndarray,
    det_y: float,
    t_aline_arr: np.ndarray,
    t_mid: float,
    dx_motion_arr: np.ndarray,
    dy_motion_arr: np.ndarray,
    dz_motion_arr: np.ndarray,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    w0: float,
    z_focus: float,
    z_r: float,
    cos_accept: float,
    # Spectrum
    k_axis: np.ndarray,
    k0: float,
    dk: float,
    is_k_linear: bool,
    rolloff_db_per_mm: float,
    # Phantom grid & materials
    labels: np.ndarray,
    opl_top: np.ndarray,
    att_top: np.ndarray,
    n_med: np.ndarray,
    dn: np.ndarray,
    mu_a: np.ndarray,
    mu_s: np.ndarray,
    r_eff: np.ndarray,
    tt_params: np.ndarray,
    is_dyn_mat: np.ndarray,
    dz: float,
    dy: float,
    dx: float,
    x_min: float,
    y_min: float,
    # Particle CSR hashes
    stat_offsets: np.ndarray,
    stat_pos: np.ndarray,
    stat_amp: np.ndarray,
    dyn_offsets: np.ndarray,
    dyn_pos: np.ndarray,
    dyn_vel: np.ndarray,
    dyn_amp: np.ndarray,
    # Engine settings
    max_order: int,
    include_fresnel: bool,
    ss_gain: float,
    ms_gain: float,
    interface_gain: float,
    photon_seeds: np.ndarray,
    failed: np.ndarray,
    # Outputs (N_x, N_k)
    out_all_re: np.ndarray,
    out_all_im: np.ndarray,
    out_ss_re: np.ndarray,
    out_ss_im: np.ndarray,
    out_ms_re: np.ndarray,
    out_ms_im: np.ndarray,
) -> None:
    """Parallel Numba kernel tracing all A-lines of one B-scan.

    Separates each launched Gaussian ray into:
      1. Ballistic coherent single-scattering (SS): traverses the tissue continuously
         with exact Beer-Lambert attenuation (shadowing) and Fresnel interface reflections,
         accumulating every particle inside the focal interaction kernel deterministically
         at its exact continuous position r_i(t_a) for true speckle & Doppler phase.
      2. True free-path Monte Carlo multiple-scattering (MS): samples physical step sizes
         s = -ln(u)/mu_s, spins with the Mie/TT phase function, and scores confocal NEE
         backscatter with proper solid-angle scaling for authentic MS tails below vessels.
    """
    nz, ny, nx = labels.shape
    n_alines = det_x_arr.shape[0]
    n_photons = pupil_x.shape[0]
    inv_sqrt_n = 1.0 / math.sqrt(float(n_photons))
    n_bg = n_med[0]

    # Gaussian incident intensity 2/(pi*w^2) times cross section pi*r_eff^2.
    # Integrate the same per-steradian PDF over the same pupil as the MS estimator.
    ss_scale = np.zeros(256, dtype=np.float64)
    for label in range(1, 256):
        if mu_s[label] > 0.0:
            pb = collection_probability(-1.0, cos_accept, tt_params[label])
            ss_scale[label] = ss_gain * math.sqrt(2.0 * pb) * r_eff[label] / w0

    # Identify dynamic (blood) material label once
    blood_lbl = 201
    for lbl_i in range(1, 256):
        if is_dyn_mat[lbl_i]:
            blood_lbl = lbl_i
            break

    for a in prange(n_alines):
        det_x = det_x_arr[a]
        dt_mid = t_aline_arr[a] - t_mid
        mdx = dx_motion_arr[a]
        mdy = dy_motion_arr[a]
        mdz = dz_motion_arr[a]
        beam_x = det_x - mdx
        beam_y = det_y - mdy
        motion_opl_offset = 2.0 * n_bg * mdz

        n_k = k_axis.shape[0]
        acc_ss_re = np.zeros(n_k, dtype=np.float64)
        acc_ss_im = np.zeros(n_k, dtype=np.float64)
        acc_ms_re = np.zeros(n_k, dtype=np.float64)
        acc_ms_im = np.zeros(n_k, dtype=np.float64)

        # --- Pass 1: Analytical Gaussian-Beam Coherent Single-Scattering (SS) ---
        # Integrates every static & dynamic scatterer inside the 2D confocal focal PSF
        # once per A-line (exact continuous position -> authentic dense Rayleigh speckle & Doppler).
        opl_b = 0.5 * motion_opl_offset
        weight_b = 1.0
        prev_lbl = 0
        prev_n = n_bg
        ix_c = int(math.floor((beam_x - x_min) / dx))
        iy_c = int(math.floor((beam_y - y_min) / dy))
        d_scale = ss_scale[blood_lbl]

        for iz in range(nz):
            z_top = iz * dz
            z_bot = (iz + 1) * dz
            in_col = 0 <= ix_c < nx and 0 <= iy_c < ny
            lbl_c = labels[iz, iy_c, ix_c] if in_col else 0
            n_cur = n_med[lbl_c] + dn[iz, iy_c, ix_c] if in_col else n_bg
            mu_t_cur = mu_a[lbl_c] + mu_s[lbl_c]

            # Fresnel specular reflection at refractive-index interface
            if include_fresnel and lbl_c != prev_lbl and abs(n_cur - prev_n) > 1e-4:
                r_f = (prev_n - n_cur) / (prev_n + n_cur)
                w_conf = confocal_coupling_weight(0.0, 0.0, z_top, z_focus, w0, z_r, 1.0, cos_accept)
                amp_f = interface_gain * weight_b * weight_b * r_f * w_conf
                phi_gf = 2.0 * gouy_phase(z_top, z_focus, z_r)
                opl_rtf = 2.0 * opl_b
                ro_f = _rolloff_scalar(0.5 * opl_rtf, rolloff_db_per_mm)
                _accumulate_phasor(
                    acc_ss_re, acc_ss_im, amp_f, opl_rtf, phi_gf, k_axis, k0, dk, is_k_linear, ro_f
                )
                weight_b *= math.sqrt(max(1.0 - r_f * r_f, 0.0))

            prev_lbl = lbl_c
            prev_n = n_cur

            # 2D Gaussian confocal PSF integration across depth slab [z_top, z_bot)
            # Search conservatively, then evaluate the PSF at each continuous
            # particle depth so grid refinement does not move the beam waist.
            w_z = max(beam_waist_at_z(z_top, z_focus, w0, z_r), beam_waist_at_z(z_bot, z_focus, w0, z_r))
            r_search = 2.2 * w_z
            r_search2 = r_search * r_search
            rad_x = int(math.ceil(r_search / dx))
            rad_y = int(math.ceil(r_search / dy))
            ix0 = max(0, ix_c - rad_x)
            ix1 = min(nx - 1, ix_c + rad_x)
            iy0 = max(0, iy_c - rad_y)
            iy1 = min(ny - 1, iy_c + rad_y)
            dz0 = max(0, iz - 1)
            dz1 = min(nz - 1, iz + 1)

            for niy in range(iy0, iy1 + 1):
                base_row = (iz * ny + niy) * nx
                for nix in range(ix0, ix1 + 1):
                    v_lin = base_row + nix
                    v_lbl = labels[iz, niy, nix]
                    col_opl = opl_top[iz, niy, nix] + 0.5 * motion_opl_offset
                    col_att = att_top[iz, niy, nix]
                    # Static tissue scatterers
                    if v_lbl != 0 and (not is_dyn_mat[v_lbl]) and mu_s[v_lbl] > 0.0 and r_eff[v_lbl] > 0.0:
                        s_scale = ss_scale[v_lbl]
                        n_v = n_med[v_lbl] + dn[iz, niy, nix]
                        mu_t_v = mu_a[v_lbl] + mu_s[v_lbl]
                        start = stat_offsets[v_lin]
                        end = stat_offsets[v_lin + 1]
                        for sp in range(start, end):
                            dx_p = stat_pos[sp, 0] - beam_x
                            dy_p = stat_pos[sp, 1] - beam_y
                            d2 = dx_p * dx_p + dy_p * dy_p
                            if d2 > r_search2:
                                continue
                            pz = stat_pos[sp, 2]
                            beam_w = _ss_beam_weight(d2, pz, z_focus, w0, z_r)
                            dz_in = pz - z_top
                            opl_rt = 2.0 * (col_opl + dz_in * n_v)
                            att_in = col_att * math.exp(-0.5 * mu_t_v * dz_in)
                            amp = s_scale * stat_amp[sp] * beam_w * att_in * att_in
                            phi_g = 2.0 * gouy_phase(pz, z_focus, z_r)
                            ro = _rolloff_scalar(0.5 * opl_rt, rolloff_db_per_mm)
                            _accumulate_phasor(
                                acc_ss_re, acc_ss_im, amp, opl_rt, phi_g, k_axis, k0, dk, is_k_linear, ro
                            )

                    # Dynamic blood scatterers (check neighboring z slabs to catch axial advection)
                    if d_scale > 0.0 and dyn_pos.shape[0] > 0:
                        n_b = n_med[blood_lbl] + dn[iz, niy, nix]
                        mu_t_b = mu_a[blood_lbl] + mu_s[blood_lbl]
                        for niz in range(dz0, dz1 + 1):
                            d_lin = (niz * ny + niy) * nx + nix
                            d_start = dyn_offsets[d_lin]
                            d_end = dyn_offsets[d_lin + 1]
                            for dp in range(d_start, d_end):
                                pz = dyn_pos[dp, 2] + dyn_vel[dp, 2] * dt_mid
                                if pz < z_top or pz >= z_bot:
                                    continue
                                px = dyn_pos[dp, 0] + dyn_vel[dp, 0] * dt_mid
                                py = dyn_pos[dp, 1] + dyn_vel[dp, 1] * dt_mid
                                dx_p = px - beam_x
                                dy_p = py - beam_y
                                d2 = dx_p * dx_p + dy_p * dy_p
                                if d2 > r_search2:
                                    continue
                                beam_w = _ss_beam_weight(d2, pz, z_focus, w0, z_r)
                                dz_in = pz - z_top
                                opl_rt = 2.0 * (col_opl + dz_in * n_b)
                                att_in = col_att * math.exp(-0.5 * mu_t_b * dz_in)
                                amp = d_scale * dyn_amp[dp] * beam_w * att_in * att_in
                                phi_g = 2.0 * gouy_phase(pz, z_focus, z_r)
                                ro = _rolloff_scalar(0.5 * opl_rt, rolloff_db_per_mm)
                                _accumulate_phasor(
                                    acc_ss_re, acc_ss_im, amp, opl_rt, phi_g, k_axis, k0, dk, is_k_linear, ro
                                )

            opl_b += dz * n_cur
            if lbl_c != 0:
                weight_b *= math.exp(-0.5 * mu_t_cur * dz)

        # Pass 2. Each iteration consumes exactly one scattering order.
        if max_order > 1 and ms_gain > 0.0:
            for p in range(n_photons):
                rng_state = photon_seeds[p]
                x = beam_x + pupil_x[p]
                y = beam_y + pupil_y[p]
                z = 0.0
                ux, uy, uz = gaussian_launch_direction(pupil_x[p], pupil_y[p], z, z_focus, z_r)
                weight_m = 1.0
                # Both exterior legs measured from the same reference plane as SS.
                opl_m = motion_opl_offset
                for order in range(1, max_order + 1):
                    rng_state, u0 = _rng_next(rng_state)
                    step, path, att, lbl = trace_leg(
                        x, y, z, ux, uy, uz, math.inf, -math.log(u0),
                        labels, n_med, dn, mu_a, mu_s, dz, dy, dx, x_min, y_min,
                    )
                    if lbl == TRUNCATED:
                        failed[a] = True
                        break
                    if lbl == ESCAPED:
                        break
                    x += step * ux
                    y += step * uy
                    z += step * uz
                    opl_m += path
                    weight_m *= att

                    if order >= 2:
                        dx_d, dy_d, dz_d = beam_x - x, beam_y - y, -z
                        dist = math.sqrt(dx_d * dx_d + dy_d * dy_d + dz_d * dz_d)
                        if dist > 0.0:
                            rx, ry, rz = dx_d / dist, dy_d / dist, dz_d / dist
                            coupling = confocal_coupling_weight(
                                x - beam_x, y - beam_y, z, z_focus, w0, z_r, -rz, cos_accept
                            )
                            if coupling > 1e-8:
                                _, ret_opl, ret_att, status = trace_leg(
                                    x, y, z, rx, ry, rz, dist, math.inf,
                                    labels, n_med, dn, mu_a, mu_s, dz, dy, dx, x_min, y_min,
                                )
                                if status == TRUNCATED:
                                    failed[a] = True
                                    break
                                probability = collection_probability(
                                    ux * rx + uy * ry + uz * rz, cos_accept, tt_params[lbl]
                                )
                                # Each launch carries 1/N incident power. Sum fields
                                # with physical path phase and no extra roulette gain.
                                amp = ms_gain * inv_sqrt_n * weight_m * math.sqrt(probability) * coupling * ret_att
                                opl_rt = opl_m + ret_opl
                                phi_g = 2.0 * gouy_phase(z, z_focus, z_r)
                                ro = _rolloff_scalar(0.5 * opl_rt, rolloff_db_per_mm)
                                _accumulate_phasor(
                                    acc_ms_re, acc_ms_im, amp, opl_rt, phi_g, k_axis, k0, dk, is_k_linear, ro
                                )
                    if order == max_order:
                        break
                    rng_state, u1 = _rng_next(rng_state)
                    rng_state, u2 = _rng_next(rng_state)
                    rng_state, u3 = _rng_next(rng_state)
                    tt = tt_params[lbl]
                    cost = tt_sample_cos_theta(u1, u2, tt[0], tt[1], tt[2], tt[3], tt[4])
                    ux, uy, uz = _spin_direction(ux, uy, uz, cost, 2.0 * math.pi * u3)

        for m in range(n_k):
            out_ss_re[a, m] = acc_ss_re[m]
            out_ss_im[a, m] = acc_ss_im[m]
            out_ms_re[a, m] = acc_ms_re[m]
            out_ms_im[a, m] = acc_ms_im[m]
            out_all_re[a, m] = acc_ss_re[m] + acc_ms_re[m]
            out_all_im[a, m] = acc_ss_im[m] + acc_ms_im[m]


class FullWaveMCEngine:
    """Particle-fixed Full-Wave Monte Carlo simulator with Confocal NEE."""

    def __init__(self, config: SimulationConfig, phantom: Phantom3D | None = None) -> None:
        self.config = config
        self.phantom = phantom if phantom is not None else build_phantom(config)
        self.spectrum = build_spectrum_grid(config.source)

    def run(
        self,
        *,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        bscan_cb: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
    ) -> EngineOutput:
        """Run simulation across all configured B-scans / C-scan slices."""
        t0 = time.perf_counter()
        cfg = self.config
        ph = self.phantom
        spec = self.spectrum

        if cfg.engine.n_threads > 0:
            numba.set_num_threads(cfg.engine.n_threads)

        phantom_fov_y = (ph.shape[1] - 1) * float(ph.voxel_size_um[1])
        traj = generate_motion_trajectory(cfg.optics, cfg.motion, seed=cfg.engine.seed, fov_y_um=phantom_fov_y)
        n_bscan, n_alines = traj.t_s.shape
        n_k = cfg.source.n_k

        # Compute Gaussian beam optics at center wavelength
        n_ref = float(cfg.tissue.layers[0].n_medium) if cfg.tissue.layers else cfg.tissue.n_background
        w0 = cfg.optics.effective_beam_waist_um(cfg.source.center_wavelength_um, n_ref)
        z_r = cfg.optics.rayleigh_range_um(cfg.source.center_wavelength_um, n_ref)
        z_focus = cfg.optics.focal_depth_um
        w_launch = float(beam_waist_at_z(0.0, z_focus, w0, z_r))
        # Objective acceptance cosine derived from Gaussian beam divergence
        theta_div = (cfg.source.center_wavelength_um / n_ref) / (math.pi * w0)
        cos_accept = math.cos(min(math.pi * 0.45, 2.2 * theta_div))

        pupil_x, pupil_y = generate_stratified_pupil_offsets(cfg.engine.n_photons_per_aline, w_launch)

        # A stable independent stream per launch, paired across grids, orders and repeat scans.
        photon_seeds = np.random.SeedSequence([cfg.engine.seed, 0x4D53]).generate_state(
            cfg.engine.n_photons_per_aline, dtype=np.uint64
        )
        failed = np.zeros(n_alines, dtype=np.bool_)

        # Build static CSR spatial hash once for the entire volume
        if progress_cb:
            progress_cb(0.02, "Building static CSR particle hash...")
        static_hash: CSRParticleHash = build_csr_hash(
            ph.scatterers.static_pos_um,
            ph.scatterers.static_amp,
            ph.shape,
            ph.voxel_size_um,
            ph.x_min_um,
            ph.y_min_um,
        )

        # Precompute static 3D per-column cumulative OPL at voxel tops (eliminates lateral phase jumps).
        opl_top = self._precompute_column_opl(ph)

        # Allocate outputs (N_bscan, N_k, N_x)
        e_sample = np.zeros((n_bscan, n_k, n_alines), dtype=np.complex64)
        interferogram = np.zeros((n_bscan, n_k, n_alines), dtype=np.float32)
        e_ss_all = np.zeros_like(e_sample) if cfg.engine.separate_ss_ms else None
        e_ms_all = np.zeros_like(e_sample) if cfg.engine.separate_ss_ms else None

        # Pre-allocate per-B-scan float64 buffers (N_x, N_k)
        buf_all_re = np.empty((n_alines, n_k), dtype=np.float64)
        buf_all_im = np.empty((n_alines, n_k), dtype=np.float64)
        buf_ss_re = np.empty((n_alines, n_k), dtype=np.float64)
        buf_ss_im = np.empty((n_alines, n_k), dtype=np.float64)
        buf_ms_re = np.empty((n_alines, n_k), dtype=np.float64)
        buf_ms_im = np.empty((n_alines, n_k), dtype=np.float64)

        n_anchors = max(1, cfg.engine.n_anchor_wavelengths)
        anchor_wl = ph.materials.anchor_wl_um
        det_rng = np.random.default_rng(cfg.engine.seed + 31337)
        diff_rng = np.random.default_rng(cfg.engine.seed + 7717)

        # Adaptive chunking so dynamic particles stay well inside their 3x3x3 hash neighborhood
        dt_aline = cfg.optics.dt_aline_s
        chunk_size = self._compute_chunk_size(ph, n_alines, dt_aline)

        # Cumulative Brownian offset updated once per B-scan (coherent across chunks within a B-scan)
        n_dyn = ph.scatterers.dyn_pos0_um.shape[0]
        brownian_offset = np.zeros((n_dyn, 3), dtype=np.float64)
        prev_t_mid: float | None = None

        n_chunks_per_bscan = max(1, math.ceil(n_alines / chunk_size))
        total_chunks = max(1, n_bscan * n_anchors * n_chunks_per_bscan)
        done_chunks = 0
        global _JIT_WARMED

        for b in range(n_bscan):
            if cancel_event is not None and cancel_event.is_set():
                break

            t_row = traj.t_s[b]
            t_bscan_mid = float(0.5 * (t_row[0] + t_row[-1]))
            if prev_t_mid is not None and cfg.flow.diffusion_um2_s > 0.0 and n_dyn > 0:
                dt_br = max(0.0, t_bscan_mid - prev_t_mid)
                if dt_br > 0.0:
                    brownian_offset += diff_rng.normal(
                        0.0, math.sqrt(2.0 * cfg.flow.diffusion_um2_s * dt_br), size=(n_dyn, 3)
                    )
            prev_t_mid = t_bscan_mid

            def _run_chunk_set(
                mu_s_tbl,
                r_eff_tbl,
                tt_tbl,
                *,
                _b: int = b,
                _t_row: np.ndarray = t_row,
                _brownian_offset: np.ndarray = brownian_offset,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                nonlocal done_chunks
                global _JIT_WARMED
                att_top = self._precompute_column_attenuation(ph, mu_s_tbl)
                for c_idx, a0 in enumerate(range(0, n_alines, chunk_size), start=1):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    a1 = min(n_alines, a0 + chunk_size)
                    if progress_cb and not _JIT_WARMED and done_chunks == 0:
                        progress_cb(
                            0.05,
                            f"Compiling Numba MC kernels (first run) & tracing chunk 1/{total_chunks}...",
                        )
                    t_slice = _t_row[a0:a1]
                    t_chunk_mid = float(0.5 * (t_slice[0] + t_slice[-1]))
                    dyn_pos, dyn_vel = advance_dynamic_particles(
                        ph.scatterers, t_chunk_mid, diffusion_um2_s=0.0, rng=None
                    )
                    if n_dyn > 0:
                        dyn_pos = dyn_pos + _brownian_offset
                    dyn_hash = build_csr_hash(
                        dyn_pos,
                        ph.scatterers.dyn_amp,
                        ph.shape,
                        ph.voxel_size_um,
                        ph.x_min_um,
                        ph.y_min_um,
                        vel_um_s=dyn_vel,
                    )
                    _trace_bscan_kernel(
                        traj.scan_x_um[a0:a1],
                        float(traj.scan_y_um[_b]),
                        t_slice,
                        t_chunk_mid,
                        traj.dx_um[_b, a0:a1],
                        traj.dy_um[_b, a0:a1],
                        traj.dz_um[_b, a0:a1],
                        pupil_x,
                        pupil_y,
                        float(w0),
                        float(z_focus),
                        float(z_r),
                        float(cos_accept),
                        spec.k_rad_um,
                        spec.k0_rad_um,
                        spec.dk_linear_rad_um,
                        spec.is_k_linear,
                        float(cfg.source.rolloff_db_per_mm),
                        ph.labels,
                        opl_top,
                        att_top,
                        ph.materials.n_medium,
                        ph.dn_field,
                        ph.materials.mu_a_um_inv,
                        mu_s_tbl,
                        r_eff_tbl,
                        tt_tbl,
                        ph.materials.is_dynamic,
                        float(ph.voxel_size_um[0]),
                        float(ph.voxel_size_um[1]),
                        float(ph.voxel_size_um[2]),
                        float(ph.x_min_um),
                        float(ph.y_min_um),
                        static_hash.offsets,
                        static_hash.pos_um,
                        static_hash.amp,
                        dyn_hash.offsets,
                        dyn_hash.pos_um,
                        dyn_hash.vel_um_s,
                        dyn_hash.amp,
                        int(cfg.engine.max_scattering_order),
                        bool(cfg.engine.include_fresnel_interfaces),
                        cfg.engine.ss_field_gain,
                        cfg.engine.ms_field_gain,
                        cfg.engine.interface_field_gain,
                        photon_seeds,
                        failed[a0:a1],
                        buf_all_re[a0:a1],
                        buf_all_im[a0:a1],
                        buf_ss_re[a0:a1],
                        buf_ss_im[a0:a1],
                        buf_ms_re[a0:a1],
                        buf_ms_im[a0:a1],
                    )
                    if failed[a0:a1].any():
                        line = a0 + int(np.argmax(failed[a0:a1]))
                        raise RuntimeError(f"Truncated MC path at B-scan {_b}, A-line {line}. Discarding partial field.")
                    _JIT_WARMED = True
                    done_chunks += 1
                    if progress_cb:
                        progress_cb(
                            0.05 + 0.95 * (done_chunks / total_chunks),
                            f"Tracing B-scan {_b + 1}/{n_bscan} · chunk {c_idx}/{n_chunks_per_bscan} ({done_chunks}/{total_chunks})",
                        )
                return (
                    (buf_all_re + 1j * buf_all_im).T.copy(),
                    (buf_ss_re + 1j * buf_ss_im).T.copy(),
                    (buf_ms_re + 1j * buf_ms_im).T.copy(),
                )

            if n_anchors == 1:
                e_b, e_ss_b, e_ms_b = _run_chunk_set(
                    ph.materials.mu_s_um_inv,
                    ph.materials.r_eff_um,
                    ph.materials.tt_params,
                )
            else:
                anchor_e = np.empty((n_anchors, n_k, n_alines), dtype=np.complex128)
                anchor_ss = np.empty_like(anchor_e)
                anchor_ms = np.empty_like(anchor_e)
                for ia in range(n_anchors):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    ae, ass, ams = _run_chunk_set(
                        ph.materials.mu_s_anchors[ia],
                        ph.materials.r_eff_anchors[ia],
                        ph.materials.tt_anchors[ia],
                    )
                    anchor_e[ia] = ae
                    anchor_ss[ia] = ass
                    anchor_ms[ia] = ams

                if cancel_event is not None and cancel_event.is_set():
                    break

                e_b, e_ss_b, e_ms_b = self._interpolate_spectral_anchors(
                    spec.lambda_um, anchor_wl, anchor_e, anchor_ss, anchor_ms
                )

            if cancel_event is not None and cancel_event.is_set():
                break

            # Generate raw interferogram with detector physics & noise
            ig_b = apply_detector_model(
                e_b,
                spec,
                cfg.source,
                phase_jitter_rad=traj.phase_jitter_rad[b],
                rng=det_rng,
            )

            e_sample[b] = e_b.astype(np.complex64)
            interferogram[b] = ig_b
            if e_ss_all is not None and e_ms_all is not None:
                e_ss_all[b] = e_ss_b.astype(np.complex64)
                e_ms_all[b] = e_ms_b.astype(np.complex64)

            if bscan_cb is not None:
                bscan_cb(b, ig_b, e_sample[b])

        elapsed = time.perf_counter() - t0
        if progress_cb and not (cancel_event is not None and cancel_event.is_set()):
            progress_cb(1.0, f"MC transport finished ({n_bscan} B-scan(s), {elapsed:.2f} s)")

        return EngineOutput(
            e_sample=e_sample,
            interferogram=interferogram,
            e_ss=e_ss_all,
            e_ms=e_ms_all,
            spectrum=spec,
            trajectory=traj,
            elapsed_s=elapsed,
        )

    @staticmethod
    def _compute_chunk_size(ph: Phantom3D, n_alines: int, dt_aline: float) -> int:
        if ph.scatterers.dyn_vel_um_s.shape[0] == 0:
            return n_alines
        v_max_um_s = float(np.max(np.linalg.norm(ph.scatterers.dyn_vel_um_s, axis=1)))
        if v_max_um_s <= 1e-6:
            return n_alines
        min_vox = float(min(ph.voxel_size_um))
        max_half_chunk = int(0.35 * min_vox / max(v_max_um_s * dt_aline, 1e-12))
        return max(4, min(n_alines, min(32, 2 * max(1, max_half_chunk))))

    @staticmethod
    def _precompute_column_opl(ph: Phantom3D) -> np.ndarray:
        n_vox_vol = ph.materials.n_medium[ph.labels] + ph.dn_field
        dz_f = float(ph.voxel_size_um[0])
        opl_top = np.zeros_like(n_vox_vol, dtype=np.float64)
        opl_top[1:] = np.cumsum(n_vox_vol[:-1] * dz_f, axis=0)
        return opl_top

    @staticmethod
    def _precompute_column_attenuation(ph: Phantom3D, mu_s_tbl: np.ndarray) -> np.ndarray:
        dz_f = float(ph.voxel_size_um[0])
        mu_t_vol = ph.materials.mu_a_um_inv[ph.labels] + mu_s_tbl[ph.labels]
        tau_top = np.zeros_like(mu_t_vol, dtype=np.float64)
        tau_top[1:] = np.cumsum(mu_t_vol[:-1] * dz_f, axis=0)
        return np.exp(-0.5 * tau_top)

    @staticmethod
    def _interpolate_spectral_anchors(
        wl: np.ndarray,
        anchor_wl: np.ndarray,
        anchor_e: np.ndarray,
        anchor_ss: np.ndarray,
        anchor_ms: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_anchors = anchor_e.shape[0]
        n_k = wl.shape[0]
        idx_hi = np.clip(np.searchsorted(anchor_wl, wl, side="right"), 1, n_anchors - 1)
        idx_lo = idx_hi - 1
        w_hi = np.clip((wl - anchor_wl[idx_lo]) / (anchor_wl[idx_hi] - anchor_wl[idx_lo]), 0.0, 1.0)[:, None]
        k_idx = np.arange(n_k)
        return (
            (1.0 - w_hi) * anchor_e[idx_lo, k_idx] + w_hi * anchor_e[idx_hi, k_idx],
            (1.0 - w_hi) * anchor_ss[idx_lo, k_idx] + w_hi * anchor_ss[idx_hi, k_idx],
            (1.0 - w_hi) * anchor_ms[idx_lo, k_idx] + w_hi * anchor_ms[idx_hi, k_idx],
        )
