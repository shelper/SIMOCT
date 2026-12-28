"""Paired, forward-only SIMOCT resolution study. Run with python -m octsim.validation --seeds 64."""

import argparse
import json

import numpy as np
from scipy.stats import t

from octsim.config import SimulationConfig, TissueLayerConfig
from octsim.engines import FullWaveMCEngine
from octsim.phantom.scene import Phantom3D, build_phantom, build_phantom_preview

SPACINGS = (10.0, 5.0, 2.5, 1.25)
EXTENT = (220, 80, 120)  # z,y,x in µm


def slab_config(seed):
    cfg = SimulationConfig()
    cfg.source.n_k = 128
    cfg.source.center_wavelength_nm = 1300
    cfg.source.detector_mode = "physical"
    cfg.source.rolloff_db_per_mm = 0.0
    cfg.optics.scan_rate_hz = 100_000
    cfg.optics.n_alines = 20
    cfg.optics.fov_x_um = 60
    cfg.optics.focal_depth_um = 110
    cfg.optics.surface_z_um = 20
    cfg.tissue.grid_shape = tuple(size // 5 for size in EXTENT)
    cfg.tissue.voxel_size_um = (5.0,) * 3
    cfg.tissue.surface_roughness_um = cfg.tissue.heterogeneity_level = cfg.tissue.ri_fluctuation_std = 0
    cfg.tissue.layers = [
        TissueLayerConfig(
            thickness_um=80, n_medium=1.38, mu_s_override_mm_inv=8, g_override=0.8, number_density_um3=0.004
        ),
        TissueLayerConfig(
            thickness_um=120, n_medium=1.40, mu_s_override_mm_inv=12, g_override=0.8, number_density_um3=0.006
        ),
    ]
    cfg.engine.seed = seed
    cfg.engine.n_photons_per_aline = 1024
    cfg.engine.max_scattering_order = 8
    cfg.engine.separate_ss_ms = True
    cfg.engine.include_fresnel_interfaces = False
    return cfg


def resample(cfg, cloud, pitch):
    """Sample the same two interfaces and continuous index field at cell centers."""
    cfg.tissue.grid_shape = tuple(round(size / pitch) for size in EXTENT)
    cfg.tissue.voxel_size_um = (pitch,) * 3
    scene = build_phantom_preview(cfg)
    z, y, x = [(np.arange(n) + 0.5) * pitch for n in scene.shape]
    scene.dn_field[:] = 0.002 * np.sin(2 * np.pi * x / 90) * np.cos(2 * np.pi * y[:, None] / 80)
    scene.dn_field *= np.cos(2 * np.pi * z[:, None, None] / 180) + 0.7
    scene.dn_field[scene.labels == 0] = 0
    return Phantom3D(**vars(scene), scatterers=cloud)


def fields(cfg, scene):
    out = FullWaveMCEngine(cfg, scene).run()
    return {
        name: a.astype(np.complex128).ravel()
        for name, a in (("ss", out.e_ss), ("ms", out.e_ms), ("total", out.e_sample))
    }


def paired_errors(candidate, reference):
    a, b = np.linalg.norm(candidate), np.linalg.norm(reference)
    if min(a, b) <= 0:
        raise ValueError("No field support. Increase the sample area or photon count.")
    return abs(20 * np.log10(a / b)), abs(1 - np.vdot(reference, candidate) / (a * b))


def summarize(errors):
    # 95% t interval over independent seeds, paired within each seed.
    data = np.asarray(errors)
    mean = data.mean(axis=0)
    half = t.ppf(0.975, len(data) - 1) * data.std(axis=0, ddof=1) / np.sqrt(len(data))
    return dict(mean=mean.tolist(), half_width=half.tolist(), passed=bool(np.all(mean + half < [0.5, 0.02])))


def study(seeds):
    errors = {p: {k: [] for k in ("ss", "ms", "total")} for p in SPACINGS[:-1]}
    sweeps = {}
    for seed in seeds:
        cfg = slab_config(seed)
        cloud = build_phantom(cfg).scatterers
        runs = {p: fields(cfg, resample(cfg, cloud, p)) for p in SPACINGS}
        for p, components in errors.items():
            for name, samples in components.items():
                samples.append(paired_errors(runs[p][name], runs[SPACINGS[-1]][name]))

        def record(key, values):
            powers = [np.mean(abs(values[name]) ** 2) for name in ("ss", "ms", "total")]
            sweeps.setdefault(key, []).append(powers)

        # Different launch counts change speckle. Report ensemble powers,
        # not pointwise field convergence, for these independent controls.
        scene = resample(cfg, cloud, 2.5)
        for count, order in ((256, 8), (1024, 8), (4096, 8), (1024, 4), (1024, 12)):
            cfg.engine.n_photons_per_aline = count
            cfg.engine.max_scattering_order = order
            record(f"N{count}_order{order}", fields(cfg, scene))

        # Fixed bead cross section. Vary concentration and thickness separately.
        for thickness, mu_s in ((100, 0.2), (100, 6), (200, 6), (200, 12)):
            cfg = slab_config(seed)
            cfg.tissue.layers = [
                TissueLayerConfig(
                    thickness_um=thickness,
                    n_medium=1.38,
                    number_density_um3=mu_s / 2000,
                    mu_s_override_mm_inv=mu_s,
                    g_override=0.8,
                )
            ]
            record(f"slab{thickness}um_mu{mu_s}", fields(cfg, build_phantom(cfg)))

    grids = {p: {k: summarize(v) for k, v in components.items()} for p, components in errors.items()}
    selected = next((p for p in grids if all(v["passed"] for v in grids[p].values())), None)
    return dict(
        seeds=list(seeds),
        reference_um=SPACINGS[-1],
        selected_um=selected,
        metrics=["absolute_power_difference_db", "absolute_complex_correlation_error"],
        grid=grids,
        power_columns=["ss", "ms", "total"],
        sweeps={
            key: dict(
                mean_power=np.mean(rows, axis=0).tolist(),
                sem=(np.std(rows, axis=0, ddof=1) / np.sqrt(len(rows))).tolist(),
            )
            for key, rows in sweeps.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=64)
    args = parser.parse_args()
    if args.seeds < 2:
        parser.error("At least two independent seeds are required.")
    print(json.dumps(study(range(101, 101 + args.seeds)), indent=2, allow_nan=False))
