"""3D layered turbid tissue generator with spatially correlated Gaussian Random Field heterogeneity."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from octsim.config.schema import TissueConfig

BG_LABEL = 0
WALL_LABEL = 200
BLOOD_LABEL = 201


def generate_grf_3d(
    shape: tuple[int, int, int],
    voxel_size_um: tuple[float, float, float],
    corr_len_um: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a zero-mean unit-std 3D correlated Gaussian Random Field."""
    sigma_vox = tuple(max(0.5, corr_len_um / max(v, 1e-6)) for v in voxel_size_um)
    noise = rng.standard_normal(shape, dtype=np.float32)
    field = gaussian_filter(noise, sigma=sigma_vox, mode="reflect")
    std = float(np.std(field))
    if std > 1e-8:
        field /= std
    return field


def generate_surface_heightmap(
    ny: int,
    nx: int,
    dy: float,
    dx: float,
    roughness_um: float,
    corr_len_um: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a smooth 2D correlated surface undulation map (zero-mean)."""
    if roughness_um <= 0.0:
        return np.zeros((ny, nx), dtype=np.float32)
    sigma = (max(0.5, corr_len_um / max(dy, 1e-6)), max(0.5, corr_len_um / max(dx, 1e-6)))
    raw = rng.standard_normal((ny, nx), dtype=np.float32)
    hm = gaussian_filter(raw, sigma=sigma, mode="reflect")
    std = float(np.std(hm))
    if std > 1e-8:
        hm = hm * (roughness_um / std)
    return hm


def build_layered_tissue(
    cfg: TissueConfig,
    surface_z_um: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 3D labeled tissue volume, heterogeneity field, and refractive index perturbation.

    Returns:
        labels: uint8 array of shape (Nz, Ny, Nx), 0=background, 1..N=layers.
        het_field: float32 array of shape (Nz, Ny, Nx), zero-mean unit-std GRF (or zeros if eta=0).
        dn_field: float32 array of shape (Nz, Ny, Nx), local refractive index fluctuation.
    """
    nz, ny, nx = cfg.grid_shape
    dz, dy, dx = cfg.voxel_size_um
    z_coords = (np.arange(nz, dtype=np.float32) + 0.5) * dz

    labels = np.zeros((nz, ny, nx), dtype=np.uint8)
    corr_len = cfg.heterogeneity_corr_um
    surf_map = generate_surface_heightmap(
        ny, nx, dy, dx, cfg.surface_roughness_um, corr_len * 1.5, rng
    )

    cumulative_z = np.full((ny, nx), surface_z_um, dtype=np.float32) + surf_map
    z_grid = z_coords[:, None, None]

    for idx, layer in enumerate(cfg.layers, start=1):
        # An internal surface is shared by the layers on either side.
        # Perturb it once, before assigning the shallower layer.
        top_z = cumulative_z
        bot_z = top_z + float(layer.thickness_um)
        if idx < len(cfg.layers) and cfg.surface_roughness_um > 0.0:
            undul = generate_surface_heightmap(
                ny, nx, dy, dx, cfg.surface_roughness_um * 0.7, corr_len * 1.2, rng
            )
            bot_z = np.maximum(top_z, bot_z + undul)
        mask = (z_grid >= top_z[None, :, :]) & (z_grid < bot_z[None, :, :])
        labels[mask] = np.uint8(idx)
        cumulative_z = bot_z

    if cfg.heterogeneity_level > 0.0 or cfg.ri_fluctuation_std > 0.0:
        het_field = generate_grf_3d(cfg.grid_shape, cfg.voxel_size_um, corr_len, rng)
    else:
        het_field = np.zeros(cfg.grid_shape, dtype=np.float32)

    dn_field = (het_field * np.float32(cfg.ri_fluctuation_std)).astype(np.float32)
    dn_field[labels == BG_LABEL] = 0.0
    return labels, het_field, dn_field
