"""Unit tests for pure Quad-View state helpers, lazy top-level API, and NPZ optional fields."""

from __future__ import annotations

import numpy as np

import octsim
from octsim.gui.quad_state import (
    axis_span,
    compute_coupled_ranges,
    effective_tissue_index,
    project_cscan,
    roi_index_slice,
    sim_physical_z_um,
)
from octsim.io import save_dataset_npz
from octsim.simulation import SimulationResult


def test_axis_span_and_roi_index_slice():
    assert axis_span(np.array([])) == (0.0, 1.0)
    assert axis_span(np.array([5.0])) == (5.0, 6.0)
    assert axis_span(np.array([-10.0, 0.0, 25.0])) == (-10.0, 25.0)

    ax = np.linspace(0.0, 100.0, 11)  # 0, 10, ..., 100
    assert roi_index_slice(ax, None) == (0, 11)
    assert roi_index_slice(ax, (20.0, 50.0)) == (2, 6)
    assert roi_index_slice(ax, (50.0, 20.0)) == (2, 6)  # reversed bounds
    assert roi_index_slice(ax, (33.0, 34.0), min_len=2) == (2, 4) or roi_index_slice(ax, (33.0, 34.0), min_len=2) == (3, 5)
    assert roi_index_slice(np.array([]), (0.0, 1.0)) == (0, 0)


def test_project_cscan_modes_signed_and_unsigned():
    vol = np.array(
        [
            [[1.0, -4.0], [2.0, 1.0]],
            [[3.0, 2.0], [-5.0, 1.0]],
            [[0.0, 1.0], [1.0, 6.0]],
        ],
        dtype=np.float32,
    )
    z_ax = np.array([0.0, 10.0, 20.0])

    # Depth Section (mode=0)
    np.testing.assert_array_equal(project_cscan(vol, z_ax, 1, 0, None), vol[1])
    np.testing.assert_array_equal(project_cscan(vol, z_ax, 99, 0, None), vol[2])

    # MIP unsigned (mode=1, signed=False)
    mip_u = project_cscan(vol, z_ax, 0, 1, (0.0, 20.0), signed=False)
    np.testing.assert_array_equal(mip_u, np.array([[3.0, 2.0], [2.0, 6.0]], dtype=np.float32))

    # MIP signed preserves sign of largest |value|
    mip_s = project_cscan(vol, z_ax, 0, 1, (0.0, 20.0), signed=True)
    np.testing.assert_array_equal(mip_s, np.array([[3.0, -4.0], [-5.0, 6.0]], dtype=np.float32))

    # AIP (mode=2) on ROI slab z in [0, 10]
    aip = project_cscan(vol, z_ax, 0, 2, (0.0, 10.0))
    np.testing.assert_allclose(aip, np.array([[2.0, -1.0], [-1.5, 1.0]], dtype=np.float32))


def test_compute_coupled_ranges_all_sources():
    last = (100.0, 50.0, 40.0)
    bx, bz = (0.0, 100.0), (0.0, 40.0)
    cx, cy = (0.0, 100.0), (0.0, 50.0)
    az = (0.0, 40.0)

    # Zoom B-scan by 0.5x in both X and Z -> C-scan Y scales by 0.5x around center (25)
    nx, ny, nz = compute_coupled_ranges("b", (25.0, 75.0), (10.0, 30.0), cx, cy, az, last)
    assert nx == (25.0, 75.0)
    assert nz == (10.0, 30.0)
    np.testing.assert_allclose(ny, (12.5, 37.5))

    # Zoom C-scan by 0.5x in both X and Y -> B-scan Z scales by 0.5x around center (20)
    nx, ny, nz = compute_coupled_ranges("c", bx, bz, (25.0, 75.0), (12.5, 37.5), az, last)
    assert nx == (25.0, 75.0)
    assert ny == (12.5, 37.5)
    np.testing.assert_allclose(nz, (10.0, 30.0))

    # Zoom A-scan by 0.5x in Z -> B-scan X and C-scan Y both scale by 0.5x
    nx, ny, nz = compute_coupled_ranges("a", bx, bz, cx, cy, (10.0, 30.0), last)
    assert nz == (10.0, 30.0)
    np.testing.assert_allclose(nx, (25.0, 75.0))
    np.testing.assert_allclose(ny, (12.5, 37.5))


def test_top_level_lazy_api_and_npz_optional_fields(tmp_path):
    assert octsim.__version__ == "0.1.0"
    cfg = octsim.get_preset("doppler_tilted_vessels")
    assert cfg.name in octsim.list_presets()
    assert octsim.SimulationResult is SimulationResult

    z1 = np.zeros((2, 8, 4), dtype=np.float32)
    res = SimulationResult(
        config=cfg,
        interferogram=np.zeros((2, 8, 4), dtype=np.float32),
        complex_oct=np.zeros((2, 8, 4), dtype=np.complex64),
        structure_db=z1,
        z_opl_um=np.arange(8, dtype=np.float64),
        k_rad_um=np.arange(8, dtype=np.float64),
        lambda_um=np.arange(8, dtype=np.float64),
        x_um=np.arange(4, dtype=np.float64),
        y_um=np.arange(2, dtype=np.float64),
        t_s=np.zeros((2, 4), dtype=np.float64),
        motion_dx_um=np.zeros((2, 4), dtype=np.float64),
        motion_dy_um=np.zeros((2, 4), dtype=np.float64),
        motion_dz_um=np.zeros((2, 4), dtype=np.float64),
        phase_jitter_rad=np.zeros((2, 4), dtype=np.float64),
        gt_tissue_labels=np.zeros((2, 8, 4), dtype=np.uint8),
        gt_vessel_mask=np.zeros((2, 8, 4), dtype=np.bool_),
        gt_velocity_mm_s=np.zeros((2, 3, 8, 4), dtype=np.float32),
        gt_speed_mm_s=z1,
        gt_doppler_angle_deg=z1,
        gt_expected_dphi_rad=z1,
        ss_structure_db=np.ones((2, 8, 4), dtype=np.float32),
        ms_structure_db=np.full((2, 8, 4), -2.0, dtype=np.float32),
        flow_volume=np.full((2, 8, 4), 0.5, dtype=np.float32),
        flow_method="psm",
        flow_signed=True,
        flow_unit="rad",
        flow_vmin=-1.0,
        flow_vmax=1.0,
        flow_provider="local_psm",
    )
    out = save_dataset_npz(res, tmp_path / "opt.npz")
    data = np.load(out)
    assert "ss_structure_db" in data
    assert "ms_structure_db" in data
    assert "flow_preview" in data
    assert str(data["flow_method"]) == "psm"
    assert str(data["flow_provider"]) == "local_psm"
    assert float(data["flow_vmax"]) == 1.0


def test_sim_physical_z_um_matches_effective_tissue_index():
    from octsim.phantom import build_phantom

    cfg = octsim.get_preset("doppler_tilted_vessels")
    ph = build_phantom(cfg)
    z_opl = np.linspace(0.0, 700.0, 51, dtype=np.float64)
    res = SimulationResult(
        config=cfg,
        interferogram=np.zeros((1, 1, 1), dtype=np.float32),
        complex_oct=np.zeros((1, 51, 1), dtype=np.complex64),
        structure_db=np.zeros((1, 51, 1), dtype=np.float32),
        z_opl_um=z_opl,
        k_rad_um=np.zeros(1, dtype=np.float64),
        lambda_um=np.zeros(1, dtype=np.float64),
        x_um=np.zeros(1, dtype=np.float64),
        y_um=np.zeros(1, dtype=np.float64),
        t_s=np.zeros((1, 1), dtype=np.float64),
        motion_dx_um=np.zeros((1, 1), dtype=np.float64),
        motion_dy_um=np.zeros((1, 1), dtype=np.float64),
        motion_dz_um=np.zeros((1, 1), dtype=np.float64),
        phase_jitter_rad=np.zeros((1, 1), dtype=np.float64),
        gt_tissue_labels=np.zeros((1, 51, 1), dtype=np.uint8),
        gt_vessel_mask=np.zeros((1, 51, 1), dtype=np.bool_),
        gt_velocity_mm_s=np.zeros((1, 3, 51, 1), dtype=np.float32),
        gt_speed_mm_s=np.zeros((1, 51, 1), dtype=np.float32),
        gt_doppler_angle_deg=np.zeros((1, 51, 1), dtype=np.float32),
        gt_expected_dphi_rad=np.zeros((1, 51, 1), dtype=np.float32),
    )

    n_eff = effective_tissue_index(res, ph)
    assert 1.35 < n_eff < 1.42
    z_phys = sim_physical_z_um(res, ph)
    np.testing.assert_allclose(z_phys, z_opl / n_eff)

    # Config-only fallback (no phantom passed) stays close to the phantom's n_eff
    n_cfg = effective_tissue_index(res, None)
    assert abs(n_cfg - n_eff) < 0.02
