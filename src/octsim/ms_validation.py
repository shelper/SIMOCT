"""Compare local collision-phase updates with recomputed optical paths between moving particles."""

import json

import numpy as np

from octsim.config import ExplicitVesselConfig, SimulationConfig
from octsim.engines.geometry import motion_opl
from octsim.phantom.dynamics import ParticleHistory
from octsim.phantom.scene import build_phantom


def particle_reference(seed=314, paths=1024):
    """An explicit two-scatterer return in homogeneous blood with transverse laminar flow.

    Hold particle IDs fixed and recompute both lengths and endpoint beam
    weights. Independent path intensities define the correlation ensemble.
    This isolates linearization error without re-sampling free paths.
    """
    cfg = SimulationConfig()
    cfg.engine.seed = seed
    cfg.tissue.grid_shape = (40, 32, 60)
    cfg.tissue.voxel_size_um = (5.0,) * 3
    cfg.flow.explicit_vessels = [
        ExplicitVesselConfig(
            center_um=(0.0, 0.0, 110.0),
            length_um=260.0,
            radius_um=55.0,
            peak_velocity_mm_s=5.0,
            doppler_angle_deg=90.0,
            azimuth_deg=0.0,
        )
    ]
    cfg.flow.diffusion_um2_s = 0.0
    cfg.flow.blood_density_um3 = 0.02
    ph = build_phantom(cfg)
    times = np.array([0.0, 1e-5, 1e-4, 1e-3, 8e-3])
    positions, delta = ParticleHistory(ph, cfg).sample(times)
    rng = np.random.default_rng(seed)
    x, y, z = positions[0].T
    near = np.hypot(x, y) < 15.0
    first = rng.choice(np.flatnonzero(near & (z < 100)), paths)
    last = rng.choice(np.flatnonzero(near & (z > 120)), paths)
    p, q = positions[:, first], positions[:, last]
    length = lambda a: np.linalg.norm(a, axis=-1)  # noqa: E731
    lengths = length(p) + length(q - p) + length(q)
    index = cfg.flow.blood_n_medium
    k = 2 * np.pi / 1.3
    baseline = (p[0], q[0] - p[0], -q[0])
    directions = [v / length(v)[:, None] for v in baseline]
    overlap = np.exp(-(length(p[..., :2]) ** 2 + length(q[..., :2]) ** 2) / 100.0)
    result = []
    for i, t in enumerate(times[1:], 1):
        linear = np.array(
            [
                motion_opl(index, *a, *b, u) + motion_opl(index, *b, *c, v)
                for a, b, c, u, v in zip(*directions, delta[i, first], delta[i, last], strict=True)
            ]
        )
        exact = index * (lengths[i] - lengths[0])
        phase_error = np.angle(np.exp(-1j * k * (linear - exact)))
        ref = overlap[i] * np.exp(-1j * k * exact)
        model = overlap[0] * np.exp(-1j * k * linear)

        def g1(field):
            return np.vdot(overlap[0], field) / (length(overlap[0]) * length(field))

        result.append(
            dict(
                lag_ms=t * 1e3,
                rms_phase_rad=np.sqrt(np.mean(phase_error**2)),
                g1_reference=abs(g1(ref)),
                g1_linear=abs(g1(model)),
                relative_field_error=length(model - ref) / length(overlap[0]),
            )
        )
    return result


def bm_correlations():
    """Whole, unweighted spectral fields in the BM preset, including static tissue."""
    from octsim.config import get_preset
    from octsim.engines import FullWaveMCEngine

    cfg = get_preset("bm_scan_octa")
    cfg.optics.scan_rate_hz = 100_000.0
    cfg.optics.inter_bscan_dt_s = 0.002
    cfg.optics.n_bscan_repeats = 5
    cfg.motion.enabled = False
    cfg.flow.diffusion_um2_s = 0.0
    cfg.source.snr_db = 120.0
    rows = []
    for seed in (101, 102, 103):
        cfg.engine.seed = seed
        out = FullWaveMCEngine(cfg).run()
        row = dict(seed=seed, seconds=out.elapsed_s, travel_um=out.ms_max_displacement_um)
        for key, field in zip(("ss", "ms", "total"), (out.e_ss, out.e_ms, out.e_sample), strict=True):
            norms = np.linalg.norm(field, axis=(1, 2))
            row[key] = [float(abs(np.vdot(field[0], field[i])) / (norms[0] * norms[i])) for i in (1, 2, 4)]
        rows.append(row)
    return dict(lag_ms=[2, 4, 8], rows=rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bm", action="store_true", help="Also run the BM preset over three seeds")
    report = {"particle_reference": particle_reference()}
    if parser.parse_args().bm:
        report["bm"] = bm_correlations()
    print(json.dumps(report, indent=2, allow_nan=False))
