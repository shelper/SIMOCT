"""Headless Qt & PyVista tests for the Phantom/Simulation tabs, ROI, coupled zoom, offline PSM, and Quad-View."""

from __future__ import annotations

import os
import time
from concurrent.futures import Future

os.environ.setdefault("QT_API", "pyside6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6 import QtWidgets as W
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest

from octsim.config import get_preset
from octsim.gui.app import configure_app
from octsim.gui.main_window import MainWindow
from octsim.gui.quad_view import PHANTOM_SIGNAL_OPTIONS, SIM_SIGNAL_OPTIONS
from octsim.io import run_simulation, save_dataset_h5


def test_cache_controls(tmp_path, monkeypatch):
    from octsim.recon.provider import create_provider

    monkeypatch.setattr("octsim.recon.result_cache.cache_directory", lambda: tmp_path)
    app = W.QApplication.instance() or W.QApplication([])
    win = MainWindow()
    try:
        win.set_recon_provider(create_provider(win.params.build_config().recon))
        win.params.result_cache_mib.setValue(3)
        assert win.params.build_config().recon.result_cache_mib == 3
        assert win._recon_provider._results.limit == 3 * 1024**2
        cached = tmp_path / "result-test.npz"
        cached.touch()
        win.params.clear_results_btn.click()
        assert not cached.exists()
    finally:
        win.close()
        app.processEvents()


def test_preview_ignores_superseded_and_closed_window_results(monkeypatch):
    app = W.QApplication.instance() or W.QApplication([])
    configure_app(app)
    win = MainWindow()
    jobs = []

    def hold_job(fn):
        future = Future()
        jobs.append(future)
        return future

    monkeypatch.setattr(win._executor, "submit", hold_job)
    win.rebuild_phantom_preview()
    first = win._pending_phantom_fp
    win.params.seed.setValue(win.params.seed.value() + 1)
    win.rebuild_phantom_preview()
    second = win._pending_phantom_fp
    assert first != second
    assert jobs[0].cancelled()
    win.phantom_ready.emit(first, object(), "")
    assert win._pending_phantom_fp == second
    assert win.quad_view._phantom is None
    win.close()
    win.phantom_ready.emit(second, object(), "")
    win.quad_view.vol3d_widget._imports_finished.emit("")
    app.processEvents()
    assert win.quad_view._phantom is None
    assert win.quad_view.vol3d_widget._plotter is None


def test_gui_pyvista_quad_view_tabs_roi_and_coupled_zoom(tmp_path):
    app = W.QApplication.instance() or W.QApplication([])
    configure_app(app)

    win = MainWindow()
    qv = win.quad_view
    v3d = qv.vol3d_widget
    # Construction returns before the workers deliver the phantom and plotting imports.
    assert v3d._plotter is None
    assert qv._phantom is None
    win.resize(1200, 800)
    win.show()
    original_window = win.windowHandle()
    deadline = time.monotonic() + 30
    while v3d._plotter is None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)  # Release the GIL for the import and preview workers.
    assert win.windowHandle() is original_window
    assert v3d._plotter is not None, (win.status_label.text(), v3d._placeholder.toolTip())
    assert qv._phantom is not None
    assert v3d._canvas_stack.currentWidget() is v3d._canvas
    assert all(plot.isVisible() for plot in (qv.p_ascan, qv.p_bscan, qv.p_cscan))
    # Default preset starts in true 3D C-scan mode (Y span derived from phantom)
    assert win.params.scan_mode.currentText() == "cscan_3d"
    assert win.params.n_y.value() == 16
    assert not hasattr(win.params, "fov_y")
    assert not hasattr(win, "tabs")
    assert hasattr(win, "view_tabs")
    assert win.view_tabs.tabText(0) == "Phantom"
    assert win.view_tabs.tabText(1) == "Simulation"
    assert win.view_tabs.currentIndex() == 0
    assert qv.get_view_mode() == "phantom"

    # Removed deprecated widgets
    assert not hasattr(qv, "global_signal")
    assert not hasattr(qv, "lock_view_check")
    assert not hasattr(qv, "cscan_slab")
    assert not hasattr(qv, "y_slider")
    assert not hasattr(qv, "z_slider")
    assert not hasattr(qv, "flow_method_combo")
    assert not hasattr(qv, "motion_corr_combo")
    assert not hasattr(win.params, "motion_corr")
    assert not hasattr(v3d, "slider_a")
    assert not hasattr(v3d, "slider_b")
    assert not hasattr(v3d, "slider_c")
    assert not hasattr(v3d, "planes_check")
    assert hasattr(qv, "fit_view_btn")
    assert hasattr(qv, "roi_btn")
    assert hasattr(qv, "roi_reset_btn")
    assert not hasattr(win, "recon_uri_edit")
    assert not hasattr(win, "recon_connect_btn")
    assert not hasattr(win, "provider_badge")
    assert v3d.guides_check.isChecked()
    assert hasattr(v3d, "spin_btn")

    # Algorithm dropdown is strictly server-provided (disabled placeholder when offline)
    assert not win.params.flow_method.isEnabled()
    assert win.params.flow_method.count() == 1
    assert "offline" in win.params.flow_method.itemText(0).lower()
    assert win.params.flow_method.itemData(0) == ""

    # Recon provider endpoint lives solely in ParamsPanel Engine tab
    win.params.provider_endpoint.setText("grpc://127.0.0.1:59999")
    assert win.params.provider_endpoint.text() == "grpc://127.0.0.1:59999"
    win.params.provider_endpoint.setText("127.0.0.1:50051")
    assert win.params.provider_endpoint.text() == "127.0.0.1:50051"

    # Phantom mode shows phantom signals & dual-axis interferogram preview on startup
    ph_items = [qv.ascan_combo.itemText(i) for i in range(qv.ascan_combo.count())]
    assert ph_items == PHANTOM_SIGNAL_OPTIONS
    assert win._result is None
    assert qv.ascan_sig_check.isChecked()
    assert qv.ascan_ig_check.isChecked()
    assert qv.ascan_ig_curve.isVisible()
    assert qv.ascan_hline.isVisible()
    assert qv.ascan_sig_dot.isVisible()
    assert qv.ascan_ig_hline.isVisible()
    assert qv.ascan_ig_dot.isVisible()
    assert qv.p_ascan.getPlotItem().getAxis("right").isVisible()
    assert len(qv.ascan_ig_curve.getData()[0]) > 0

    # Pre-simulation (phantom preview): dragging C-scan line syncs and updates B-scan
    _, y_ph, _ = qv._active_3d_axes()
    iy_a = max(0, len(y_ph) // 4)
    iy_b = min(len(y_ph) - 1, (3 * len(y_ph)) // 4)
    qv.cscan_hline.setPos(float(y_ph[iy_a]))
    qv._on_y_line_dragged(qv.cscan_hline)
    assert qv._iy == iy_a
    b_img_a = qv.img_bscan.image.copy()
    qv.cscan_hline.setPos(float(y_ph[iy_b]))
    qv._on_y_line_dragged(qv.cscan_hline)
    assert qv._iy == iy_b
    assert not np.array_equal(b_img_a, qv.img_bscan.image)

    # Real Qt click on C-scan viewport in Phantom mode moves BOTH X and Y lines and updates B-Scan
    app.processEvents()
    c_vb = qv.p_cscan.getViewBox()
    c_rect_ph = c_vb.sceneBoundingRect()
    QTest.mouseClick(
        qv.p_cscan.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        qv.p_cscan.mapFromScene(QPointF(c_rect_ph.left() + c_rect_ph.width() * 0.3, c_rect_ph.top() + c_rect_ph.height() * 0.2)),
    )
    app.processEvents()
    iy_click_top, y_click_top = qv._iy, qv.cscan_hline.value()
    b_img_top = qv.img_bscan.image.copy()
    QTest.mouseClick(
        qv.p_cscan.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        qv.p_cscan.mapFromScene(QPointF(c_rect_ph.left() + c_rect_ph.width() * 0.7, c_rect_ph.top() + c_rect_ph.height() * 0.8)),
    )
    app.processEvents()
    assert qv._iy != iy_click_top
    assert not np.isclose(qv.cscan_hline.value(), y_click_top)
    assert not np.array_equal(b_img_top, qv.img_bscan.image)

    # Switch to Simulation tab: auto-triggers start_simulation when no cached result
    sim_calls: list[int] = []
    orig_start = win.start_simulation

    def _mock_start():
        sim_calls.append(1)

    win.start_simulation = _mock_start  # type: ignore[method-assign]
    win.view_tabs.setCurrentIndex(1)
    app.processEvents()
    assert len(sim_calls) == 1
    assert qv.get_view_mode() == "simulation"
    assert win.rerun_btn.isVisibleTo(win) or not win.rerun_btn.isHidden()

    # Exact 4 signal items on Simulation tab
    for cb in (qv.ascan_combo, qv.bscan_combo, qv.cscan_combo, qv.vol3d_combo):
        assert [cb.itemText(i) for i in range(cb.count())] == SIM_SIGNAL_OPTIONS

    # Restore start_simulation, complete a single B-scan run with provider="none" (offline PSM)
    win.start_simulation = orig_start  # type: ignore[method-assign]
    cfg = win.params.build_config()
    cfg.optics.scan_mode = "bscan_doppler"
    cfg.optics.n_y = 1
    cfg.source.n_k = 128
    cfg.optics.n_alines = 48
    cfg.engine.n_photons_per_aline = 48
    cfg.engine.max_scattering_order = 1
    cfg.recon.provider = "none"
    win.params.load_config(cfg)
    win.start_simulation = _mock_start  # type: ignore[method-assign]
    res, ph = run_simulation(cfg)
    win._pending_sim_fp = None
    win._pending_phantom_fp = None
    win._on_finished(res, ph)
    assert win.export_btn.isEnabled()
    assert not qv._is_3d_sim()
    # Simulation tab MUST show simulated OCT data across ALL 4 views (never phantom!) even for N_y == 1
    assert not hasattr(v3d, "_embedded")
    assert v3d._is_labels is False
    assert qv.img_cscan.image is not None and qv.img_cscan.image.shape == (1, res.complex_oct.shape[2])
    assert "Ny=1" in qv.p_cscan.getPlotItem().titleLabel.text
    _, cy_single = qv.p_cscan.getViewBox().viewRange()
    assert (cy_single[1] - cy_single[0]) > 100.0
    # Simulation B-scan depth axis is scaled to physical depth (z_opl / n_eff), matching Phantom
    z_sim_phys = qv._sim_z_axis(res)
    assert z_sim_phys[-1] < res.z_opl_um[-1] * 0.8
    bscan_rect = qv.img_bscan.mapRectToParent(qv.img_bscan.boundingRect())
    np.testing.assert_allclose(bscan_rect.bottom(), z_sim_phys[-1], rtol=1e-4, atol=1e-3)
    assert "offline PSM" in win.status_label.text()

    # ParamsPanel syncs scan_mode <-> n_y
    win.params.scan_mode.setCurrentText("cscan_3d")
    assert win.params.n_y.value() == 16
    win.params.scan_mode.setCurrentText("bscan_doppler")
    assert win.params.n_y.value() == 1
    win.params.n_y.setValue(8)
    assert win.params.scan_mode.currentText() == "cscan_3d"
    win.params.load_config(cfg)
    assert win.params.n_y.value() == 1

    # Smart caching: Simulation -> Phantom -> Simulation with unchanged config does NOT re-run
    sim_calls.clear()
    win.view_tabs.setCurrentIndex(0)
    app.processEvents()
    assert qv.get_view_mode() == "phantom"
    win.view_tabs.setCurrentIndex(1)
    app.processEvents()
    assert qv.get_view_mode() == "simulation"
    assert len(sim_calls) == 0

    # Editing a sim param while on Simulation highlights Re-run WITHOUT auto-running
    orig_seed = win.params.seed.value()
    win.params.seed.setValue(orig_seed + 1)
    app.processEvents()
    assert win._sim_stale is True
    assert "settings changed" in win.rerun_btn.text()
    assert len(sim_calls) == 0

    # Switching Phantom -> Simulation after dirtying settings auto-triggers start_simulation
    win.view_tabs.setCurrentIndex(0)
    app.processEvents()
    win.view_tabs.setCurrentIndex(1)
    app.processEvents()
    assert len(sim_calls) == 1

    # Restore matching seed and finish again
    win.params.seed.setValue(orig_seed)
    win._on_finished(res, ph)
    win.start_simulation = orig_start  # type: ignore[method-assign]

    # Single B-scan (N_y == 1): C-scan line stays locked on simulated B-scan Y in Simulation mode
    assert not qv.cscan_hline.movable
    assert np.isclose(qv.cscan_hline.value(), float(res.y_um[0]))

    # Offline PSM fallback powers Doppler and Intensity / Doppler Overlay cleanly
    qv.bscan_combo.setCurrentText("Doppler")
    app.processEvents()
    for cb in (qv.ascan_combo, qv.bscan_combo, qv.cscan_combo, qv.vol3d_combo):
        assert cb.currentText() == "Doppler"
    assert qv.img_bscan.image is not None
    assert np.isnan(qv.img_bscan.image[:, -1]).all()
    assert np.isfinite(qv.img_bscan.image[:, :-1]).all()
    assert float(np.nanmax(np.abs(qv.img_bscan.image))) > 0.05

    qv.bscan_combo.setCurrentText("Intensity / Doppler Overlay")
    app.processEvents()
    assert qv.img_bscan.image is not None and qv.img_bscan.image.ndim == 3 and qv.img_bscan.image.shape[2] == 4

    qv.bscan_combo.setCurrentText("Intensity (linear)")
    app.processEvents()
    assert qv.img_bscan.image is not None and float(np.min(qv.img_bscan.image)) >= 0.0

    qv.bscan_combo.setCurrentText("Intensity (dB)")
    app.processEvents()

    # Always-on dual-axis interferogram overlay in A-scan depth modes
    assert qv.ascan_ig_curve.isVisible()
    assert len(qv.ascan_ig_curve.getData()[0]) == cfg.source.n_k

    # Verify PyVista Volume actor opacity transfer function is non-zero (uint8 LUT regression check)
    # On Simulation tab, even N_y == 1 renders simulated Intensity (dB) [-55, 0], NOT phantom labels.
    vol_actors = [a for a in v3d._plotter.actors.values() if type(a).__name__ == "Volume"]
    assert len(vol_actors) >= 1
    otf = vol_actors[0].prop.GetScalarOpacity()
    assert otf.GetValue(-55.0) == 0.0
    assert otf.GetValue(-5.0) > 0.2
    op_hi = otf.GetValue(-5.0)
    v3d.opacity_slider.setValue(35)
    app.processEvents()
    vol_actors_lo = [a for a in v3d._plotter.actors.values() if type(a).__name__ == "Volume"]
    assert vol_actors_lo[0].prop.GetScalarOpacity().GetValue(-5.0) < op_hi
    v3d.opacity_slider.setValue(85)
    app.processEvents()

    # Verify dynamic provider catalog population in ParamsPanel and MainWindow badge
    from octsim.recon.provider import AlgorithmDescriptor, AlgorithmParam, FlowReconstructionResult, ProviderStatus

    mock_st = ProviderStatus("pimlab_grpc", "PIMLab gRPC", True, "127.0.0.1:50051", "2.1.0", 2, "SERVING")
    mock_algs = [
        AlgorithmDescriptor(
            id="dls_pim",
            label="DLS-PIM",
            description="Mock DLS-PIM",
            parameters=[AlgorithmParam("strength", "Rejection κ", "float", 2.0, 0.1, 10.0, 0.1)],
            defaults={"strength": 2.0},
        ),
        AlgorithmDescriptor(id="uni_pim_cnn", label="Universal PIM-CNN", description="Mock CNN"),
    ]
    win.params.set_provider_catalog(mock_st, [])
    assert not win.params.flow_method.isEnabled()
    assert "Stable" in win.params.algorithm_description.text()
    win._on_provider_status_ready(mock_st, mock_algs)
    assert win.params.flow_method.isEnabled()
    assert [win.params.flow_method.itemText(i) for i in range(win.params.flow_method.count())] == [
        "dls_pim",
        "uni_pim_cnn",
    ]
    assert "Mock DLS-PIM" in win.params.algorithm_description.text()
    assert "strength" in win.params._dyn_widgets
    assert "Connected" in win.params.provider_status_label.text()
    assert "2 algs" in win.params.provider_status_label.text()

    # Disconnecting clears server algorithm list back to disabled offline placeholder
    off_st = ProviderStatus("pimlab_grpc", "PIMLab gRPC", False, "127.0.0.1:50051", "", 0, "Connection refused")
    win._on_provider_status_ready(off_st, [])
    assert not win.params.flow_method.isEnabled()
    assert win.params.flow_method.count() == 1
    assert "offline" in win.params.flow_method.itemText(0).lower()
    win._on_provider_status_ready(mock_st, mock_algs)
    assert win.params.flow_method.isEnabled()

    # Inject a mock FlowReconstructionResult and test syncing across all 4 signals
    fake_flow = FlowReconstructionResult(
        values=np.sin(np.linspace(-2, 2, res.complex_oct.size, dtype=np.float32)).reshape(res.complex_oct.shape),
        algorithm="dls_pim",
        label="DLS-PIM",
        unit="response",
        signed=True,
        suggested_vmin=-1.0,
        suggested_vmax=1.0,
        elapsed_ms=10,
        provider_id="pimlab_grpc",
    )
    qv.update_flow_result(fake_flow)
    for sig in SIM_SIGNAL_OPTIONS:
        qv.bscan_combo.setCurrentText(sig)
        app.processEvents()
        assert qv.ascan_combo.currentText() == sig
        assert qv.cscan_combo.currentText() == sig
        assert qv.vol3d_combo.currentText() == sig
        assert qv.ascan_ig_curve.isVisible()

    # The same limits apply to 2D slices, overlays and PyVista volumes.
    from unittest.mock import patch

    from octsim.gui.display_ranges import DisplayRanges

    def edit(dialog):
        auto, lo, hi = dialog.controls[qv._range_key("Doppler")]
        auto.setChecked(False)
        hi.setValue(0.4)
        assert lo.value() == -0.4
        auto, lo, hi = dialog.controls[qv._range_key("Intensity (dB)")]
        auto.setChecked(False)
        lo.setValue(-38)
        hi.setValue(-2)
        dialog.accept()
        return dialog.result()

    with patch.object(DisplayRanges, "exec", edit):
        qv._edit_ranges()
    assert v3d._levels == (-38, -2)
    assert v3d._flow_levels == (-0.4, 0.4)
    qv.bscan_combo.setCurrentText("Doppler")
    np.testing.assert_allclose(qv.img_bscan.getLevels(), [-0.4, 0.4])
    np.testing.assert_allclose(qv.img_cscan.getLevels(), [-0.4, 0.4])
    assert v3d._levels == (-0.4, 0.4)
    qv.bscan_combo.setCurrentText("Intensity / Doppler Overlay")

    # Independent checkable toggles for Signal and I(k) keep A-scan scale & plot geometry fixed
    win.resize(1200, 800)
    win.show()
    app.processEvents()
    app.processEvents()
    rect0 = qv.p_ascan.getViewBox().sceneBoundingRect()
    main_rng0 = qv.p_ascan.getViewBox().viewRange()
    ig_rng0 = qv.ascan_ig_vb.viewRange()

    def _assert_ascan_geometry_and_range_unchanged():
        r = qv.p_ascan.getViewBox().sceneBoundingRect()
        np.testing.assert_allclose(
            [r.x(), r.y(), r.width(), r.height()],
            [rect0.x(), rect0.y(), rect0.width(), rect0.height()],
            atol=1e-4,
        )
        np.testing.assert_allclose(qv.p_ascan.getViewBox().viewRange(), main_rng0, rtol=1e-6, atol=1e-4)
        np.testing.assert_allclose(qv.ascan_ig_vb.viewRange(), ig_rng0, rtol=1e-6, atol=1e-4)

    qv.ascan_ig_check.setChecked(False)
    app.processEvents()
    assert not qv.ascan_ig_curve.isVisible()
    assert not qv.ascan_ig_hline.isVisible()
    assert not qv.ascan_ig_dot.isVisible()
    # Keep axis slot reserved (zero geometry shift) while hiding marks, tick labels, and title
    pi_a = qv.p_ascan.getPlotItem()
    assert pi_a.getAxis("right").isVisible()
    for ax_name in ("right", "top"):
        ax = pi_a.getAxis(ax_name)
        assert ax.label.opacity() == 0.0
        assert ax.textPen().color().alpha() == 0
        assert ax.tickPen().color().alpha() == 0
    _assert_ascan_geometry_and_range_unchanged()

    qv.ascan_sig_check.setChecked(False)
    app.processEvents()
    assert not qv.ascan_curve.isVisible()
    assert not qv.ascan_hline.isVisible()
    assert not qv.ascan_sig_dot.isVisible()
    _assert_ascan_geometry_and_range_unchanged()

    qv.ascan_ig_check.setChecked(True)
    app.processEvents()
    for ax_name in ("right", "top"):
        ax = pi_a.getAxis(ax_name)
        assert ax.label.opacity() == 1.0
        assert ax.textPen().color().alpha() == 255
        assert ax.tickPen().color().alpha() == 255
    qv.ascan_sig_check.setChecked(True)
    app.processEvents()
    _assert_ascan_geometry_and_range_unchanged()

    # Regression test: Fit View MUST NOT alter I(k) scale when I(k) is unchecked
    ig_rng_before = qv.ascan_ig_vb.viewRange()
    qv.ascan_ig_check.setChecked(False)
    app.processEvents()
    qv.fit_view_btn.click()
    app.processEvents()
    np.testing.assert_allclose(qv.ascan_ig_vb.viewRange(), ig_rng_before, rtol=1e-6, atol=1e-4)
    qv._render_ascan(fit_y=False)
    app.processEvents()
    np.testing.assert_allclose(qv.ascan_ig_vb.viewRange(), ig_rng_before, rtol=1e-6, atol=1e-4)
    qv.ascan_ig_check.setChecked(True)
    app.processEvents()
    np.testing.assert_allclose(qv.ascan_ig_vb.viewRange(), ig_rng_before, rtol=1e-6, atol=1e-4)

    # Maximize / Restore every single quadrant
    for key in ("a", "b", "c", "3d"):
        qv.toggle_maximize(key)
        app.processEvents()
        assert qv.get_maximized_key() == key
        for k2, (frame, _) in qv._quads.items():
            assert frame.isVisibleTo(qv) == (k2 == key)
        qv.restore_quad_layout()
        app.processEvents()
        assert qv.get_maximized_key() is None

    # Test 3D C-scan (N_y > 1) automatically switches all views to simulated 3D OCT volume
    cfg3 = get_preset("vascular_tree_3d_cscan")
    cfg3.source.n_k = 128
    cfg3.optics.n_alines = 32
    cfg3.optics.n_y = 4
    cfg3.engine.n_photons_per_aline = 32
    cfg3.engine.max_scattering_order = 1
    cfg3.recon.provider = "none"
    win.params.load_config(cfg3)
    cfg3 = win.params.build_config()
    res3, ph3 = run_simulation(cfg3)
    win._on_finished(res3, ph3)
    qv.update_flow_result(
        FlowReconstructionResult(
            values=np.sin(np.linspace(-2, 2, res3.complex_oct.size, dtype=np.float32)).reshape(res3.complex_oct.shape),
            algorithm="dls_pim",
            label="DLS-PIM",
            unit="response",
            signed=True,
            suggested_vmin=-1.0,
            suggested_vmax=1.0,
            elapsed_ms=12,
            provider_id="pimlab_grpc",
        )
    )
    assert qv._is_3d_sim()
    assert not hasattr(v3d, "_embedded")
    assert qv.p_cscan.getPlotItem().titleLabel.text == ""
    qv.bscan_combo.setCurrentText("Intensity (dB)")
    app.processEvents()
    vol_actors_oct = [a for a in v3d._plotter.actors.values() if type(a).__name__ == "Volume"]
    assert len(vol_actors_oct) == 1
    otf_oct = vol_actors_oct[0].prop.GetScalarOpacity()
    assert otf_oct.GetValue(-55.0) == 0.0
    assert otf_oct.GetValue(-5.0) > 0.2

    qv.bscan_combo.setCurrentText("Intensity / Doppler Overlay")
    app.processEvents()
    shot3 = v3d.get_last_screenshot()
    assert shot3 is not None and float(shot3.std()) > 5.0

    # Coupled scaling + Fit View
    qv.fit_all_views()
    app.processEvents()
    full_bx, full_bz = qv.p_bscan.getViewBox().viewRange()
    full_cx, full_cy = qv.p_cscan.getViewBox().viewRange()
    full_cy_span = full_cy[1] - full_cy[0]
    assert np.isclose(v3d._zoom_level, 1.0)

    mid_x = 0.5 * (full_bx[0] + full_bx[1])
    mid_z = 0.5 * (full_bz[0] + full_bz[1])
    qx = 0.25 * (full_bx[1] - full_bx[0])
    qz = 0.25 * (full_bz[1] - full_bz[0])
    qv.p_bscan.getViewBox().setRange(xRange=(mid_x - qx, mid_x + qx), yRange=(mid_z - qz, mid_z + qz), padding=0)
    app.processEvents()
    new_cx, new_cy = qv.p_cscan.getViewBox().viewRange()
    new_az, _ = qv.p_ascan.getViewBox().viewRange()
    np.testing.assert_allclose(new_cx, [mid_x - qx, mid_x + qx], rtol=1e-3, atol=1e-2)
    np.testing.assert_allclose(new_az, [mid_z - qz, mid_z + qz], rtol=1e-3, atol=1e-2)
    assert (new_cy[1] - new_cy[0]) < 0.7 * full_cy_span
    assert v3d._zoom_level > 1.5

    qv.fit_view_btn.click()
    app.processEvents()
    assert np.isclose(v3d._zoom_level, 1.0)
    restored_bx, _ = qv.p_bscan.getViewBox().viewRange()
    np.testing.assert_allclose(restored_bx, full_bx, rtol=1e-2, atol=1.0)

    # 3D ROI setting state: toggles regions, updates C-Scan MIP, crops PyVista 3D bounds, resets cleanly
    full_bounds = v3d._vol_grid.bounds
    assert not qv.roi_confirm_btn.isVisible()
    assert not qv.roi_reset_btn.isVisible()
    button_background = qv.roi_btn.grab().toImage().pixelColor(5, 4)
    qv.roi_btn.click()
    app.processEvents()
    assert qv.roi_btn.grab().toImage().pixelColor(5, 4) == button_background
    assert qv.roi_confirm_btn.grab().toImage().pixelColor(5, 4) != button_background
    assert qv.roi_confirm_btn.isVisible() and qv.roi_confirm_btn.text() == "Confirm"
    assert qv.roi_reset_btn.text() == "Reset"
    assert qv.ascan_z_roi.isVisible()
    assert qv.bscan_x_roi.isVisible()
    assert qv.cscan_y_roi.isVisible()
    assert qv.roi_reset_btn.isVisibleTo(qv)

    qv.bscan_combo.setCurrentText("Intensity (dB)")
    qv.cscan_mode.setCurrentIndex(1)  # MIP (ROI z)
    app.processEvents()
    mip_full = qv.img_cscan.image.copy()

    z_lo, z_hi = float(qv._sim_z_axis(res3)[0]), float(qv._sim_z_axis(res3)[-1])
    x_lo, x_hi = float(res3.x_um[0]), float(res3.x_um[-1])
    y_lo, y_hi = float(res3.y_um[0]), float(res3.y_um[-1])
    qv.ascan_z_roi.setRegion((z_lo + 0.1 * (z_hi - z_lo), z_lo + 0.35 * (z_hi - z_lo)))
    qv._on_roi_finished("z")
    qv.bscan_x_roi.setRegion((x_lo + 0.2 * (x_hi - x_lo), x_lo + 0.8 * (x_hi - x_lo)))
    qv._on_roi_finished("x")
    qv.cscan_y_roi.setRegion((y_lo + 0.25 * (y_hi - y_lo), y_lo + 0.75 * (y_hi - y_lo)))
    qv._on_roi_finished("y")
    app.processEvents()

    mip_crop = qv.img_cscan.image.copy()
    assert not np.array_equal(mip_full, mip_crop)
    crop_bounds = v3d._vol_grid.bounds
    assert (crop_bounds[1] - crop_bounds[0]) < (full_bounds[1] - full_bounds[0]) * 0.8
    assert (crop_bounds[3] - crop_bounds[2]) < (full_bounds[3] - full_bounds[2]) * 0.9
    assert (crop_bounds[5] - crop_bounds[4]) < (full_bounds[5] - full_bounds[4]) * 0.5

    # A cached tab round trip must preserve the physical crop and the camera,
    # even though the phantom and simulated volumes use different sampling.
    roi = (qv._roi_x, qv._roi_y, qv._roi_z)
    qv.roi_confirm_btn.click()
    assert not qv.roi_btn.isChecked()
    assert not qv.roi_confirm_btn.isVisible() and not qv.roi_reset_btn.isVisible()
    assert not any(item.isVisible() for item in (qv.ascan_z_roi, qv.bscan_x_roi, qv.cscan_y_roi))
    qv.p_bscan.getViewBox().setRange(xRange=new_cx, yRange=new_az, padding=0)
    v3d.rotate_camera(26, 14)
    app.processEvents()
    pose = np.array(list(v3d._plotter.camera_position))
    direction = np.array(v3d._plotter.camera.direction)
    qv.sync_check.click()
    qv.bscan_combo.setCurrentText("Doppler")
    assert qv.cscan_combo.currentText() == "Intensity (dB)"
    win.view_tabs.setCurrentIndex(0)
    app.processEvents()
    assert not qv.sync_check.isChecked()
    assert (qv._roi_x, qv._roi_y, qv._roi_z) == roi
    np.testing.assert_allclose(v3d._plotter.camera.direction, direction, atol=1e-6)
    np.testing.assert_allclose(qv.p_bscan.getViewBox().viewRange(), [new_cx, new_az])
    assert v3d._zoom_level > 1.5
    qv.roi_btn.click()
    for item, bounds in zip((qv.bscan_x_roi, qv.cscan_y_roi, qv.ascan_z_roi), roi, strict=True):
        np.testing.assert_allclose(item.getRegion(), bounds)
    win.view_tabs.setCurrentIndex(1)
    app.processEvents()
    assert not win._running and qv.roi_confirm_btn.isVisible()
    np.testing.assert_allclose(v3d._vol_grid.bounds, crop_bounds)
    np.testing.assert_allclose(list(v3d._plotter.camera_position), pose, atol=1e-6)
    np.testing.assert_array_equal(qv.img_cscan.image, mip_crop)
    qv.sync_check.click()
    assert all(cb.currentText() == "Doppler" for cb in qv._combos.values())
    qv.bscan_combo.setCurrentText("Intensity (dB)")
    win.view_tabs.setCurrentIndex(0)
    assert qv.sync_check.isChecked()
    qv.fit_view_btn.click()
    assert (qv._roi_x, qv._roi_y, qv._roi_z) == roi
    qv.roi_reset_btn.click()
    assert not qv.roi_btn.isChecked() and not qv.roi_reset_btn.isVisible()
    win.view_tabs.setCurrentIndex(1)
    app.processEvents()
    np.testing.assert_allclose(qv.p_bscan.getViewBox().viewRange(), [full_bx, full_bz])
    assert np.isclose(v3d._zoom_level, 1.0)
    reset_bounds = v3d._vol_grid.bounds
    np.testing.assert_allclose(reset_bounds, full_bounds, rtol=1e-4, atol=1e-3)
    qv.roi_btn.setChecked(False)
    app.processEvents()
    assert not qv.ascan_z_roi.isVisible()

    # Clicking A-scan, B-scan, and C-scan navigates indices & uses PlotWidget.getViewBox()
    class _DummyClickEvent:
        def __init__(self, pos):
            self._pos = pos

        def scenePos(self):
            return self._pos

        def button(self):
            return Qt.MouseButton.LeftButton

    def _rect_pt(rect, fx: float, fy: float):
        return type(rect.topLeft())(rect.left() + rect.width() * fx, rect.top() + rect.height() * fy)

    b_rect = qv.p_bscan.getViewBox().sceneBoundingRect()
    qv._on_bscan_clicked(_DummyClickEvent(_rect_pt(b_rect, 0.25, 0.30)))
    idx_b1 = (qv._ix, qv._iy, qv._iz)
    assert idx_b1 == v3d._slice_idx
    qv._on_bscan_clicked(_DummyClickEvent(_rect_pt(b_rect, 0.75, 0.70)))
    idx_b2 = (qv._ix, qv._iy, qv._iz)
    assert idx_b2 == v3d._slice_idx
    assert idx_b2[0] != idx_b1[0] and idx_b2[2] != idx_b1[2]

    a_rect = qv.p_ascan.getViewBox().sceneBoundingRect()
    qv._on_ascan_clicked(_DummyClickEvent(_rect_pt(a_rect, 0.20, 0.50)))
    assert (qv._ix, qv._iy, qv._iz) == v3d._slice_idx
    assert qv._iz != idx_b2[2]
    assert qv.ascan_hline.isVisible()
    assert qv.ascan_ig_hline.isVisible()
    assert qv._ascan_sig_arr is not None and qv._ascan_ig_arr is not None
    assert np.isclose(qv.ascan_hline.value(), float(qv._ascan_sig_arr[qv._iz]), rtol=1e-5, atol=1e-5)
    _, ig_y = qv.ascan_ig_dot.getData()
    assert len(ig_y) == 1 and np.isclose(qv.ascan_ig_hline.value(), float(ig_y[0]), rtol=1e-5, atol=1e-5)

    c_rect = qv.p_cscan.getViewBox().sceneBoundingRect()
    qv._on_cscan_clicked(_DummyClickEvent(_rect_pt(c_rect, 0.20, 0.20)))
    idx_c1 = (qv._ix, qv._iy, qv._iz)
    assert idx_c1 == v3d._slice_idx
    qv._on_cscan_clicked(_DummyClickEvent(_rect_pt(c_rect, 0.80, 0.80)))
    idx_c2 = (qv._ix, qv._iy, qv._iz)
    assert idx_c2 == v3d._slice_idx
    assert idx_c2[0] != idx_c1[0] and idx_c2[1] != idx_c1[1]

    # 3D C-scan (N_y > 1): real Qt click on C-scan viewport moves BOTH X and Y lines
    c_rect_3d = qv.p_cscan.getViewBox().sceneBoundingRect()
    QTest.mouseClick(
        qv.p_cscan.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        qv.p_cscan.mapFromScene(QPointF(c_rect_3d.left() + c_rect_3d.width() * 0.25, c_rect_3d.top() + c_rect_3d.height() * 0.2)),
    )
    app.processEvents()
    iy_3d_top, y_3d_top = qv._iy, qv.cscan_hline.value()
    QTest.mouseClick(
        qv.p_cscan.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        qv.p_cscan.mapFromScene(QPointF(c_rect_3d.left() + c_rect_3d.width() * 0.75, c_rect_3d.top() + c_rect_3d.height() * 0.8)),
    )
    app.processEvents()
    assert qv._iy != iy_3d_top
    assert not np.isclose(qv.cscan_hline.value(), y_3d_top)

    # 3D C-scan (N_y > 1): dragging C-scan cross-section line updates B-scan & 3D slice index
    assert qv.cscan_hline.movable
    qv.cscan_hline.setPos(float(res3.y_um[0]))
    qv._on_y_line_dragged(qv.cscan_hline)
    assert qv._iy == 0 and np.isclose(qv.cscan_hline.value(), float(res3.y_um[0]))
    assert v3d._slice_idx[1] == 0
    b3_img_0 = qv.img_bscan.image.copy()
    last_b = len(res3.y_um) - 1
    qv.cscan_hline.setPos(float(res3.y_um[last_b]))
    qv._on_y_line_dragged(qv.cscan_hline)
    assert qv._iy == last_b and np.isclose(qv.cscan_hline.value(), float(res3.y_um[last_b]))
    assert v3d._slice_idx[1] == last_b
    assert not np.array_equal(b3_img_0, qv.img_bscan.image)

    # Physical (x, y, z) crosshair sync between Simulation (3D) and Phantom tabs
    z_s, y_s, x_s = qv._active_3d_axes()
    target_x = float(x_s[len(x_s) // 4])
    target_y = float(y_s[len(y_s) // 3])
    target_z = float(z_s[len(z_s) // 3])
    qv.bscan_vline.setPos(target_x)
    qv._on_x_line_dragged(qv.bscan_vline)
    qv.cscan_hline.setPos(target_y)
    qv._on_y_line_dragged(qv.cscan_hline)
    qv.bscan_hline.setPos(target_z)
    qv._on_z_line_dragged(qv.bscan_hline)
    sx, sy, sz = qv.bscan_vline.value(), qv.cscan_hline.value(), qv.bscan_hline.value()

    qv.set_view_mode("phantom")
    app.processEvents()
    dz_p, dy_p, dx_p = qv._phantom.voxel_size_um
    assert abs(qv.bscan_vline.value() - sx) <= dx_p
    assert abs(qv.cscan_vline.value() - sx) <= dx_p
    assert abs(qv.cscan_hline.value() - sy) <= dy_p
    assert abs(qv.bscan_hline.value() - sz) <= dz_p
    assert abs(qv.ascan_zline.value() - sz) <= dz_p

    # Move crosshair in Phantom (inside shared physical range) and verify switching back to Simulation syncs
    z_p, y_p, x_p = qv._active_3d_axes()
    z_shared = float(z_s[len(z_s) // 2])
    qv.bscan_vline.setPos(float(x_p[(3 * len(x_p)) // 4]))
    qv._on_x_line_dragged(qv.bscan_vline)
    qv.cscan_hline.setPos(float(y_p[(2 * len(y_p)) // 3]))
    qv._on_y_line_dragged(qv.cscan_hline)
    qv.bscan_hline.setPos(z_shared)
    qv._on_z_line_dragged(qv.bscan_hline)
    px, py, pz = qv.bscan_vline.value(), qv.cscan_hline.value(), qv.bscan_hline.value()

    qv.set_view_mode("simulation")
    app.processEvents()
    dx_s = float(abs(x_s[1] - x_s[0]))
    dy_s = float(abs(y_s[1] - y_s[0]))
    dz_s = float(abs(z_s[1] - z_s[0]))
    assert abs(qv.bscan_vline.value() - px) <= dx_s
    assert abs(qv.cscan_vline.value() - px) <= dx_s
    assert abs(qv.cscan_hline.value() - py) <= dy_s
    assert abs(qv.bscan_hline.value() - pz) <= dz_s
    assert abs(qv.ascan_zline.value() - pz) <= dz_s

    # Visiting single 2D B-scan Simulation (N_y==1) syncs x/z and preserves Phantom y on return
    qv.set_view_mode("phantom")
    app.processEvents()
    x_saved, y_saved, z_saved = qv.bscan_vline.value(), qv.cscan_hline.value(), qv.bscan_hline.value()
    qv.roi_btn.click()
    qv.cscan_y_roi.setRegion((-55.0, 35.0))
    qv.ascan_z_roi.setRegion((60.0, 600.0))
    qv.roi_confirm_btn.click()
    qv.set_result(res, ph)  # store N_y==1 without resetting cursor
    qv.set_view_mode("simulation")
    app.processEvents()
    assert abs(qv.bscan_vline.value() - x_saved) <= float(abs(res.x_um[1] - res.x_um[0]))
    assert abs(qv.bscan_hline.value() - z_saved) <= float(abs(res.z_opl_um[1] - res.z_opl_um[0]))
    qv.set_view_mode("phantom")
    app.processEvents()
    assert np.isclose(qv.cscan_hline.value(), y_saved)
    qv.roi_btn.click()
    np.testing.assert_allclose(qv.cscan_y_roi.getRegion(), [-55.0, 35.0])
    np.testing.assert_allclose(qv.ascan_z_roi.getRegion(), [60.0, 600.0])

    # Export HDF5
    out_file = save_dataset_h5(res3, tmp_path / "pyvista_3d.h5")
    assert out_file.exists() and out_file.stat().st_size > 1024

    win.close()
    app.processEvents()


def test_detector_mode_and_fine_grid_round_trip():
    from octsim.gui.panels.params_panel import ParamsPanel

    app = W.QApplication.instance() or W.QApplication([])
    cfg = get_preset("bm_scan_octa")
    cfg.source.detector.gain = 1.2345678901234
    cfg.source.rolloff_db_per_mm = 4.123456789
    cfg.tissue.voxel_size_um = (1.25, 1.25, 1.25)
    panel = ParamsPanel(cfg)
    try:
        labels = [label.text() for label in panel.findChildren(W.QLabel)]
        assert labels.count("MS field gain") == 1
        assert panel.detector_box.isHidden()
        panel.detector_mode.setCurrentText("physical")
        assert not panel.snr_db.isEnabled()
        assert not panel.detector_box.isHidden()
        panel.detector_controls["reference_power"].setValue(2.5)
        panel.field_gains["ms_field_gain"].setValue(0.5)
        updated = panel.build_config()
        assert updated.source.detector_mode == "physical"
        assert updated.source.detector.gain == cfg.source.detector.gain
        assert updated.source.rolloff_db_per_mm == cfg.source.rolloff_db_per_mm
        assert updated.source.detector.reference_power == 2.5
        assert updated.engine.ms_field_gain == 0.5
        assert updated.tissue.voxel_size_um == cfg.tissue.voxel_size_um
    finally:
        panel.close()
        app.processEvents()


def test_forward_controls_round_trip():
    from octsim.gui.panels.params_panel import ParamsPanel

    app = W.QApplication.instance() or W.QApplication([])
    cfg = get_preset("bm_scan_octa")
    cfg.motion.pivot_um = (3., -1., 20.)
    cfg.motion.pose_csv = "root.csv"
    cfg.optics.exposure_s = 3.5e-6
    cfg.optics.exposure_samples = 7
    cfg.optics.beam_motion = "continuous"
    cfg.flow.external.kind = "manifest"
    panel = ParamsPanel(cfg)
    try:
        assert panel.interface_rms.value() == cfg.tissue.interface_rms_um
        assert not panel.interface_rms.isEnabled()
        panel.fresnel.setChecked(True)
        assert panel.interface_rms.isEnabled()
        panel.interface_rms.setValue(0.13)
        panel.dynamic_ms.setChecked(False)
        panel.sweep_nodes.setValue(12)
        result = panel.build_config()
        assert result.tissue.interface_rms_um == 0.13
        assert not result.engine.dynamic_ms and result.source.sweep_nodes == 12
        assert result.motion.pivot_um == cfg.motion.pivot_um
        assert result.motion.pose_csv == cfg.motion.pose_csv
        assert result.optics.beam_motion == "continuous"
        assert result.optics.exposure_s == cfg.optics.exposure_s
        assert result.optics.exposure_samples == 7
        assert result.flow.external.kind == "manifest"
    finally:
        panel.close()
        app.processEvents()


def test_phantom_preview_uses_manifest_depth_origin():
    from types import SimpleNamespace

    from octsim.gui.quad_state import compute_preview_interferogram, sim_physical_z_um
    from octsim.gui.quad_view import QuadViewWidget
    from octsim.optics.spectrum import build_spectrum_grid
    from octsim.phantom import build_phantom

    cfg = get_preset("bm_scan_octa")
    cfg.tissue.grid_shape = (20, 16, 16)
    ph = build_phantom(cfg)
    spec = build_spectrum_grid(cfg.source)
    _, before = compute_preview_interferogram(ph, spec, 8, 8)
    ph.z_origin_um = 25.
    _, after = compute_preview_interferogram(ph, spec, 8, 8)
    assert not np.array_equal(after, before)
    z, _, _ = QuadViewWidget._phantom_axes(SimpleNamespace(_phantom=ph))
    assert z[0] == 25. + ph.voxel_size_um[0] / 2
    assert z[-1] == ph.z_max_um - ph.voxel_size_um[0] / 2
    exterior = ph.materials.n_medium[0] * 25.
    result = SimpleNamespace(z_opl_um=np.array([0., exterior/2, exterior]))
    np.testing.assert_allclose(sim_physical_z_um(result, ph), [0., 12.5, 25.])
