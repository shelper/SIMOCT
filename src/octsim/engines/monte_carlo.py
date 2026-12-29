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
from octsim.engines.geometry import box_interval, motion_opl, point_path, ray_profile
from octsim.engines.spatial_hash import CSRParticleHash, build_csr_hash
from octsim.engines.transport import ESCAPED, TRUNCATED, collection_probability, trace_leg
from octsim.motion.artifacts import MotionTrajectory, generate_motion_trajectory
from octsim.motion.pose import PoseFunction, beam_frames
from octsim.optics.beam import (
    beam_waist_at_z,
    confocal_coupling_weight,
    gaussian_launch_direction,
    generate_stratified_pupil_offsets,
    gouy_phase,
)
from octsim.optics.mie import tt_sample_cos_theta
from octsim.optics.spectrum import SpectrumGrid, build_spectrum_grid
from octsim.phantom.dynamics import ParticleHistory
from octsim.phantom.scene import Phantom3D, build_phantom
from octsim.phantom.tissue import BLOOD_LABEL

ProgressCallback = Callable[[float, str], None]

_JIT_WARMED = False


@dataclass
class EngineOutput:
    """Raw simulated spectral data for one or more B-scans."""

    e_sample: np.ndarray  # complex64 (N_bscan, N_k, N_x)
    interferogram: np.ndarray  # float32   (N_bscan, N_k, N_x)
    e_ss: np.ndarray | None  # complex64 (N_bscan, N_k, N_x) if separate_ss_ms
    e_ms: np.ndarray | None  # complex64 (N_bscan, N_k, N_x) if separate_ss_ms
    spectrum: SpectrumGrid
    trajectory: MotionTrajectory
    elapsed_s: float
    ms_max_displacement_um: float = 0.0
    ms_warning: str = ""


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
    half_opl_span: float = 0.0,
    rms_opl: float = 0.0,
) -> None:
    """Accumulate amp * exp(-1j * (k * opl + phi_g)) exactly across all wavenumbers."""
    n_k = k_axis.shape[0]
    w_amp = amp * rolloff_factor
    if w_amp == 0.0:
        return
    if half_opl_span != 0.0 or rms_opl != 0.0:
        for m in range(n_k):
            factor = w_amp
            if half_opl_span != 0.0:
                arg = k_axis[m] * half_opl_span
                factor *= math.sin(arg) / arg
            if rms_opl != 0.0:
                # E[exp(-i k delta_OPL)] for unresolved Gaussian height variations.
                factor *= math.exp(-0.5 * (k_axis[m] * rms_opl) ** 2)
            phase = k_axis[m] * opl + phi_g
            out_re[m] += factor * math.cos(phase)
            out_im[m] -= factor * math.sin(phase)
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


def _return_path_attenuation(x0, y0, z0, ux, uy, uz, dist_max, labels, n_med, dn, mu_a, mu_s, dz, dy, dx, x_min, y_min):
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


@njit(cache=True)
def _score_particle(
    pt,
    scale,
    half_span,
    origin,
    axis,
    aligned,
    fixed_envelope,
    iz,
    iy,
    ix,
    lbl,
    opl_top,
    att_top,
    labels,
    n_med,
    dn,
    mu_a,
    mu_s,
    dz,
    dy,
    dx,
    xmin,
    ymin,
    focus,
    waist,
    zr,
    re,
    im,
    k,
    k0,
    dk,
    linear,
    rolloff,
):
    x, y, z = pt[0], pt[1], pt[2]
    rx, ry, rz = x - origin[0], y - origin[1], z - origin[2]
    if aligned:
        depth = z if fixed_envelope else rz
        d2 = rx * rx + ry * ry
    else:
        depth = rx * axis[0] + ry * axis[1] + rz * axis[2]
        d2 = max(0.0, rx * rx + ry * ry + rz * rz - depth * depth)
    weight = _ss_beam_weight(d2, depth, focus, waist, zr)
    if weight == 0.0 or scale == 0.0:
        return
    if aligned:
        partial = z - iz * dz
        path = opl_top[iz, iy, ix] - origin[2] * n_med[0] + partial * (n_med[lbl] + dn[iz, iy, ix])
        att = att_top[iz, iy, ix] * math.exp(-0.5 * partial * (mu_a[lbl] + mu_s[lbl]))
    else:
        path, att = point_path(x, y, z, axis, depth, labels, n_med, dn, mu_a, mu_s, dz, dy, dx, xmin, ymin)
    _accumulate_phasor(
        re,
        im,
        scale * weight * att * att,
        2 * path,
        2 * gouy_phase(depth, focus, zr),
        k,
        k0,
        dk,
        linear,
        _rolloff_scalar(path, rolloff),
        half_span,
    )


@njit(parallel=True, cache=True)
def _trace_bscan_kernel(
    # Beam & scan coordinates
    origins: np.ndarray,
    bases: np.ndarray,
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
    collision_ids: np.ndarray,
    dyn_pos: np.ndarray,
    dyn_displacements: np.ndarray,
    dyn_amp: np.ndarray,
    half_spans: np.ndarray,
    fixed_envelope: bool,
    # Engine settings
    max_order: int,
    include_fresnel: bool,
    ss_gain: float,
    ms_gain: float,
    interface_gain: float,
    interface_rms_um: float,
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
    n_alines = len(origins)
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
        origin = origins[a]
        basis = bases[a]
        axis = basis[2]
        aligned = axis[2] > 0 and abs(axis[0]) + abs(axis[1]) < 1e-14
        beam_x, beam_y = origin[0], origin[1]
        motion_opl_offset = -2 * n_bg * origin[2]

        n_k = k_axis.shape[0]
        acc_ss_re = np.zeros(n_k, dtype=np.float64)
        acc_ss_im = np.zeros(n_k, dtype=np.float64)
        acc_ms_re = np.zeros(n_k, dtype=np.float64)
        acc_ms_im = np.zeros(n_k, dtype=np.float64)

        # Central-ray interfaces and truth share the same layer intersections.
        if include_fresnel and interface_gain > 0:
            profile = ray_profile(origin, axis, labels, n_med, dn, dz, dy, dx, x_min, y_min)
            prev_lbl, prev_n, transmission = 0, n_bg, 1.0
            for j in range(len(profile)):
                depth, length, path, index = profile[j, 0], profile[j, 1], profile[j, 2], profile[j, 3]
                lbl = int(profile[j, 4])
                if lbl != prev_lbl and abs(index - prev_n) > 1e-4:
                    r_f = (prev_n - index) / (prev_n + index)
                    coupling = confocal_coupling_weight(0.0, 0.0, depth, z_focus, w0, z_r, 1.0, cos_accept)
                    _accumulate_phasor(
                        acc_ss_re,
                        acc_ss_im,
                        interface_gain * transmission * r_f * coupling,
                        2 * path,
                        2 * gouy_phase(depth, z_focus, z_r),
                        k_axis,
                        k0,
                        dk,
                        is_k_linear,
                        _rolloff_scalar(path, rolloff_db_per_mm),
                        0.0,
                        2.0 * prev_n * interface_rms_um,
                    )
                    # Roughness reduces the coherent return. Transmission
                    # depends on total reflected power, including diffuse loss.
                    transmission *= 1 - r_f * r_f
                transmission *= math.exp(-length * (mu_a[lbl] + mu_s[lbl]))
                prev_lbl, prev_n = lbl, index

        # Use a conservative projected beam footprint to query the original CSR slabs.
        for iz in range(nz):
            top = iz * dz
            if abs(axis[2]) > 1e-8:
                z0 = (top - origin[2]) / axis[2]
                z1 = (top + dz - origin[2]) / axis[2]
                center = 0.5 * (z0 + z1)
                bx, by = beam_x + center * axis[0], beam_y + center * axis[1]
                if aligned:
                    radius = 2.2 * max(
                        beam_waist_at_z(top if fixed_envelope else z0, z_focus, w0, z_r),
                        beam_waist_at_z(top + dz if fixed_envelope else z1, z_focus, w0, z_r),
                    )
                else:
                    # Project a cylinder enclosing the beam throughout the volume.
                    far = abs(origin[0] - x_min) + abs(origin[1] - y_min) + abs(origin[2]) + nx * dx + ny * dy + nz * dz
                    radius = (2.2 * beam_waist_at_z(-far, z_focus, w0, z_r) + dz) / abs(axis[2])
                ix0, ix1 = (
                    max(0, int(math.floor((bx - x_min - radius) / dx))),
                    min(nx, int(math.floor((bx - x_min + radius) / dx)) + 1),
                )
                iy0, iy1 = (
                    max(0, int(math.floor((by - y_min - radius) / dy))),
                    min(ny, int(math.floor((by - y_min + radius) / dy)) + 1),
                )
            else:
                ix0, ix1, iy0, iy1 = 0, nx, 0, ny
            for iy in range(iy0, iy1):
                for ix in range(ix0, ix1):
                    v = (iz * ny + iy) * nx + ix
                    lbl = labels[iz, iy, ix]
                    if ss_scale[lbl] <= 0.0 or is_dyn_mat[lbl]:
                        continue
                    for j in range(stat_offsets[v], stat_offsets[v + 1]):
                        _score_particle(
                            stat_pos[j],
                            stat_amp[j] * ss_scale[lbl],
                            0.0,
                            origin,
                            axis,
                            aligned,
                            fixed_envelope,
                            iz,
                            iy,
                            ix,
                            lbl,
                            opl_top,
                            att_top,
                            labels,
                            n_med,
                            dn,
                            mu_a,
                            mu_s,
                            dz,
                            dy,
                            dx,
                            x_min,
                            y_min,
                            z_focus,
                            w0,
                            z_r,
                            acc_ss_re,
                            acc_ss_im,
                            k_axis,
                            k0,
                            dk,
                            is_k_linear,
                            rolloff_db_per_mm,
                        )
        # Positions already include advection, diffusion and periodic seam crossings.
        # Query the actual particle voxel at this node, never a stale chunk midpoint.
        for j in range(dyn_pos.shape[1]):
            pt = dyn_pos[a, j]
            ix = int(math.floor((pt[0] - x_min) / dx))
            iy = int(math.floor((pt[1] - y_min) / dy))
            iz = int(math.floor(pt[2] / dz))
            if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
                _score_particle(
                    pt,
                    dyn_amp[j] * ss_scale[blood_lbl],
                    half_spans[j],
                    origin,
                    axis,
                    aligned,
                    fixed_envelope,
                    iz,
                    iy,
                    ix,
                    blood_lbl,
                    opl_top,
                    att_top,
                    labels,
                    n_med,
                    dn,
                    mu_a,
                    mu_s,
                    dz,
                    dy,
                    dx,
                    x_min,
                    y_min,
                    z_focus,
                    w0,
                    z_r,
                    acc_ss_re,
                    acc_ss_im,
                    k_axis,
                    k0,
                    dk,
                    is_k_linear,
                    rolloff_db_per_mm,
                )

        # Pass 2. Each iteration consumes exactly one scattering order.
        if max_order > 1 and ms_gain > 0.0:
            for p in range(n_photons):
                rng_state = photon_seeds[p]
                px, py = pupil_x[p], pupil_y[p]
                tx, ty, tz = gaussian_launch_direction(px, py, 0.0, z_focus, z_r)
                ux = tx * basis[0, 0] + ty * basis[1, 0] + tz * axis[0]
                uy = tx * basis[0, 1] + ty * basis[1, 1] + tz * axis[1]
                uz = tx * basis[0, 2] + ty * basis[1, 2] + tz * axis[2]
                x = beam_x + px * basis[0, 0] + py * basis[1, 0]
                y = beam_y + px * basis[0, 1] + py * basis[1, 1]
                z = 0.0
                weight_m = 1.0
                opl_m = motion_opl_offset
                detector_z = 0.0
                if not aligned or (not fixed_envelope and origin[2] != 0.0):
                    detector_z = origin[2]
                    z = detector_z + px * basis[0, 2] + py * basis[1, 2]
                    entry, exit_at = box_interval((x, y, z), (ux, uy, uz), nx, ny, nz, dx, dy, dz, x_min, y_min)
                    if entry >= exit_at:
                        continue
                    entry += min(1e-9, 0.5 * (exit_at - entry))
                    x, y, z = x + entry * ux, y + entry * uy, z + entry * uz
                    opl_m = entry * n_bg
                running_shift = 0.0
                for order in range(1, max_order + 1):
                    rng_state, u0 = _rng_next(rng_state)
                    step, path, att, lbl = trace_leg(
                        x,
                        y,
                        z,
                        ux,
                        uy,
                        uz,
                        math.inf,
                        -math.log(u0),
                        labels,
                        n_med,
                        dn,
                        mu_a,
                        mu_s,
                        dz,
                        dy,
                        dx,
                        x_min,
                        y_min,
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

                    # Delay perturbations use local particle displacement only.
                    # The incoming leg is shared by continuation and NEE, but
                    # their outgoing directions (and hence phase shifts) differ.
                    moving = -1
                    if collision_ids.size and is_dyn_mat[lbl]:
                        ix = min(nx - 1, max(0, int((x - x_min) / dx)))
                        iy = min(ny - 1, max(0, int((y - y_min) / dy)))
                        iz = min(nz - 1, max(0, int(z / dz)))
                        moving = int(collision_ids[iz, iy, ix])
                        local_index = n_med[lbl] + dn[iz, iy, ix]
                    if order >= 2:
                        dx_d, dy_d, dz_d = beam_x - x, beam_y - y, detector_z - z
                        dist = math.sqrt(dx_d * dx_d + dy_d * dy_d + dz_d * dz_d)
                        if dist > 0.0:
                            rx, ry, rz = dx_d / dist, dy_d / dist, dz_d / dist
                            depth = -(dx_d * axis[0] + dy_d * axis[1] + dz_d * axis[2])
                            radial = math.sqrt(max(0.0, dist * dist - depth * depth))
                            coupling = confocal_coupling_weight(
                                radial, 0.0, depth, z_focus, w0, z_r, depth / dist, cos_accept
                            )
                            if coupling > 1e-8:
                                # The lab plane can lie inside the transformed box.
                                # Integrate through the entrance face and reference
                                # the signed exterior distance to the detector.
                                leg = nx * dx + ny * dy + nz * dz if detector_z > 0.0 else dist
                                _, ret_opl, ret_att, status = trace_leg(
                                    x,
                                    y,
                                    z,
                                    rx,
                                    ry,
                                    rz,
                                    leg,
                                    math.inf,
                                    labels,
                                    n_med,
                                    dn,
                                    mu_a,
                                    mu_s,
                                    dz,
                                    dy,
                                    dx,
                                    x_min,
                                    y_min,
                                )
                                ret_opl += (dist - leg) * n_bg
                                if status == TRUNCATED:
                                    failed[a] = True
                                    break
                                probability = collection_probability(
                                    ux * rx + uy * ry + uz * rz, cos_accept, tt_params[lbl]
                                )
                                # Each launch carries 1/N incident power. Sum fields
                                # with physical path phase and no extra roulette gain.
                                amp = ms_gain * inv_sqrt_n * weight_m * math.sqrt(probability) * coupling * ret_att
                                shift = running_shift
                                if moving >= 0:
                                    shift += motion_opl(
                                        local_index, ux, uy, uz, rx, ry, rz, dyn_displacements[a, moving]
                                    )
                                opl_rt = opl_m + ret_opl + shift
                                phi_g = 2.0 * gouy_phase(depth, z_focus, z_r)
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
                    vx, vy, vz = _spin_direction(ux, uy, uz, cost, 2.0 * math.pi * u3)
                    if moving >= 0:
                        running_shift += motion_opl(local_index, ux, uy, uz, vx, vy, vz, dyn_displacements[a, moving])
                    ux, uy, uz = vx, vy, vz

        if not np.isfinite(acc_ss_re).all():
            failed[a] = True
        for m in range(n_k):
            out_ss_re[a, m] = acc_ss_re[m]
            out_ss_im[a, m] = acc_ss_im[m]
            out_ms_re[a, m] = acc_ms_re[m]
            out_ms_im[a, m] = acc_ms_im[m]
            out_all_re[a, m] = acc_ss_re[m] + acc_ms_re[m]
            out_all_im[a, m] = acc_ss_im[m] + acc_ms_im[m]


class FullWaveMCEngine:
    """Particle-fixed Full-Wave Monte Carlo simulator with Confocal NEE."""

    def __init__(
        self,
        config: SimulationConfig,
        phantom: Phantom3D | None = None,
        *,
        pose_fn: PoseFunction | None = None,
        trajectory: MotionTrajectory | None = None,
    ) -> None:
        if trajectory is not None and pose_fn is not None:
            raise ValueError("Choose a replay trajectory or a pose function")
        self.trajectory = trajectory
        self.pose_fn = pose_fn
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
        traj = self.trajectory or generate_motion_trajectory(
            cfg.optics,
            cfg.motion,
            seed=cfg.engine.seed,
            fov_y_um=phantom_fov_y,
            source=cfg.source,
            pose_fn=self.pose_fn,
        )
        n_bscan, n_alines = traj.t_s.shape
        n_k = cfg.source.n_k
        n_nodes = traj.sample_times.shape[-1]
        if (
            traj.t_s.shape != (cfg.optics.total_bscans, cfg.optics.effective_n_alines)
            or traj.weights.shape != ((n_k,) if traj.sweep_right.size else (n_nodes,))
            or traj.sweep_right.size not in (0, n_k)
            or traj.sample_times.shape != (n_bscan, n_alines, n_nodes)
            or traj.sample_poses.shape != (n_bscan, n_alines, n_nodes, 7)
        ):
            raise ValueError("Replay dimensions disagree with the scan or spectrum")

        # Compute Gaussian beam optics at center wavelength
        n_ref = float(ph.materials.n_medium[1])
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

        n_anchors = max(1, cfg.engine.n_anchor_wavelengths)
        det_rng = np.random.default_rng(cfg.engine.seed + 31337)
        history = ParticleHistory(ph, cfg)
        half_spans = np.zeros(len(ph.scatterers.dyn_amp))
        # A single quadrature node cannot resolve phase washout. Integrate
        # constant axial velocities analytically for a stationary SS-only scan.
        if (
            cfg.optics.exposure_s
            and n_nodes == 1
            and not traj.sweep_right.size
            and cfg.optics.beam_motion == "stepped"
            and cfg.source.balanced_detection
            and not (cfg.source.detector_mode == "physical" and cfg.source.detector.shot_variance_per_power)
            and cfg.engine.max_scattering_order == 1
            and ph.segments
            and not cfg.flow.diffusion_um2_s
            and not np.any(ph.scatterers.seg_pulsatility)
            and not np.any(traj.poses[..., :3])
            and not np.any(traj.poses[..., 4:])
            and not np.any(traj.translation_rate)
            and not np.any(traj.rotation_rate)
        ):
            half_spans = cfg.optics.exposure_s * ph.materials.n_medium[BLOOD_LABEL] * ph.scatterers.dyn_vel_um_s[:, 2]
        # Bound position and displacement scratch space independently of the number of nodes.
        per_node = max(1, len(ph.scatterers.dyn_amp) * 48 + n_anchors * n_k * 96)
        chunk_size = max(1, min(128, (48 << 20) // per_node, n_alines * n_nodes))
        total_chunks = n_bscan * math.ceil(n_alines * n_nodes / chunk_size)
        done_chunks = 0
        global _JIT_WARMED

        tables = []
        for ia in range(n_anchors):
            if n_anchors == 1:
                mu_s, r_eff, tt = ph.materials.mu_s_um_inv, ph.materials.r_eff_um, ph.materials.tt_params
            else:
                mu_s, r_eff, tt = (
                    ph.materials.mu_s_anchors[ia],
                    ph.materials.r_eff_anchors[ia],
                    ph.materials.tt_anchors[ia],
                )
            tables.append((mu_s, r_eff, tt, self._precompute_column_attenuation(ph, mu_s)))

        buffers = [np.empty((chunk_size, n_k), dtype=np.float64) for _ in range(6)]
        failed = np.zeros(chunk_size, dtype=np.bool_)
        for b in range(n_bscan):
            if cancel_event is not None and cancel_event.is_set():
                break
            nodes = traj.sample_times[b].ravel()
            origins, bases = beam_frames(
                traj.sample_x_um.ravel(),
                traj.scan_y_um[b],
                traj.sample_poses[b].reshape(-1, 7),
                np.asarray(cfg.motion.pivot_um),
            )
            origins[:, 2] -= ph.z_origin_um
            integrated = np.zeros((3, n_alines, n_k), dtype=np.complex128)
            power = np.zeros((n_alines, n_k))
            for start in range(0, len(nodes), chunk_size):
                if cancel_event is not None and cancel_event.is_set():
                    break
                if progress_cb and not _JIT_WARMED and done_chunks == 0:
                    progress_cb(0.05, "Compiling Numba transport kernels")
                stop = min(start + chunk_size, len(nodes))
                size = stop - start
                positions, displacements = history.sample(nodes[start:stop])
                # Evaluate state once, outside the spectral-anchor loop.
                values = np.empty((3, n_anchors, n_k, size), dtype=np.complex128)
                for ia, (mu_s, r_eff, tt, att_top) in enumerate(tables):
                    _trace_bscan_kernel(
                        origins[start:stop],
                        bases[start:stop],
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
                        mu_s,
                        r_eff,
                        tt,
                        ph.materials.is_dynamic,
                        *map(float, ph.voxel_size_um),
                        float(ph.x_min_um),
                        float(ph.y_min_um),
                        static_hash.offsets,
                        static_hash.pos_um,
                        static_hash.amp,
                        history.ids,
                        positions,
                        displacements,
                        ph.scatterers.dyn_amp,
                        half_spans,
                        bool(traj.legacy_translation and ph.z_origin_um == 0.0),
                        int(cfg.engine.max_scattering_order),
                        bool(cfg.engine.include_fresnel_interfaces),
                        float(cfg.engine.ss_field_gain),
                        float(cfg.engine.ms_field_gain),
                        float(cfg.engine.interface_field_gain),
                        float(cfg.tissue.interface_rms_um),
                        photon_seeds,
                        failed,
                        *buffers,
                    )
                    if failed[:size].any():
                        line = (start + int(np.argmax(failed[:size]))) // n_nodes
                        raise RuntimeError(f"Truncated MC path at B-scan {b}, A-line {line}. Discarding partial field.")
                    _JIT_WARMED = True
                    for j in range(3):
                        values[j, ia] = (buffers[2 * j][:size] + 1j * buffers[2 * j + 1][:size]).T
                if n_anchors > 1:
                    combined = self._interpolate_spectral_anchors(spec.lambda_um, ph.materials.anchor_wl_um, *values)
                else:
                    combined = values[:, 0]
                for j in range(size):
                    line, node = divmod(start + j, n_nodes)
                    if traj.sweep_right.size:
                        # Each k uses at most two adjacent time nodes.
                        hi = traj.sweep_right
                        start_k, mid_k, end_k = np.searchsorted(hi, (node, node + 1, node + 2))
                        for channel in range(3):
                            spectrum = combined[channel][:, j]
                            integrated[channel, line, start_k:mid_k] += (
                                traj.weights[start_k:mid_k] * spectrum[start_k:mid_k]
                            )
                            integrated[channel, line, mid_k:end_k] += (1 - traj.weights[mid_k:end_k]) * spectrum[
                                mid_k:end_k
                            ]
                    else:
                        weight = traj.weights[node]
                        for channel in range(3):
                            integrated[channel, line] += weight * combined[channel][:, j]
                        power[line] += weight * np.abs(combined[0][:, j]) ** 2
                done_chunks += 1
                if progress_cb:
                    progress_cb(
                        0.05 + 0.95 * done_chunks / total_chunks,
                        f"Tracing B-scan {b + 1}/{n_bscan} · chunk {done_chunks}/{total_chunks}",
                    )
            if cancel_event is not None and cancel_event.is_set():
                break
            e_b, e_ss_b, e_ms_b = integrated.transpose(0, 2, 1)

            # Generate raw interferogram with detector physics & noise
            ig_b = apply_detector_model(
                e_b,
                spec,
                cfg.source,
                phase_jitter_rad=traj.phase_jitter_rad[b],
                rng=det_rng,
                mean_sample_power=power.T if n_nodes > 1 and not traj.sweep_right.size else None,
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
            ms_max_displacement_um=history.max_displacement_um,
            ms_warning=(
                "Dynamic MS uses a short-lag phase approximation. Particle travel exceeds one beam waist."
                if history.max_displacement_um > w0
                else ""
            ),
        )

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
