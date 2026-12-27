"""Headless Qt & PyVista tests for the classical OCT 3D viewer and maximizable Quad-View."""

from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyside6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6 import QtWidgets as W

from octsim.config import get_preset
from octsim.gui.app import configure_app
from octsim.gui.main_window import MainWindow
from octsim.io import run_simulation, save_dataset_h5


def test_gui_pyvista_quad_view_maximize_and_sync(tmp_path):
    app = W.QApplication.instance() or W.QApplication([])
    configure_app(app)

    win = MainWindow()
    qv = win.quad_view
    v3d = qv.vol3d_widget
    assert qv._phantom is not None
    assert not hasattr(win, "tabs")

    # No duplicate Y/Z sliders in top strip
    assert not hasattr(qv, "y_slider")
    assert not hasattr(qv, "z_slider")

    # Test single B-scan (N_y = 1): C-scan & 3D stay on 3D phantom with embedded simulated B-scan
    cfg = get_preset("doppler_tilted_vessels")
    cfg.optics.scan_mode = "bscan_doppler"
    cfg.optics.n_y = 1
    cfg.source.n_k = 128
    cfg.optics.n_alines = 48
    cfg.engine.n_photons_per_aline = 48
    cfg.engine.max_scattering_order = 1
    res, ph = run_simulation(cfg)
    win._on_finished(res, ph)
    assert win.export_btn.isEnabled()
    assert not qv._is_3d_sim()
    assert v3d._embedded is not None
    shot = v3d.get_last_screenshot()
    assert shot is not None and shot.ndim == 3 and float(shot.std()) > 5.0

    # Global signal sync updates all 4 quadrants including Structure + Flow Overlay
    for sig in ("Phase (rad)", "Doppler / Flow", "Structure + Flow Overlay", "Ground Truth", "Intensity (dB)"):
        qv.global_signal.setCurrentText(sig)
        app.processEvents()
        assert qv.ascan_combo.currentText() == sig
        assert qv.bscan_combo.currentText() == sig
        assert qv.cscan_combo.currentText() == sig
        assert qv.vol3d_combo.currentText() == sig

    # View-specific options do not clobber synced siblings
    qv.ascan_combo.setCurrentText("Interferogram I(k)")
    app.processEvents()
    assert qv.bscan_combo.currentText() == "Intensity (dB)"

    # Exercise all 4 PyVista 3D modes, Cube/Physical aspect toggle, and camera presets
    for mode_idx in (0, 1, 2, 3):
        qv.vol3d_mode.setCurrentIndex(mode_idx)
        app.processEvents()
        s = v3d.get_last_screenshot()
        assert s is not None and float(s.std()) > 2.0
    v3d.aspect_btn.setChecked(False)
    app.processEvents()
    v3d.aspect_btn.setChecked(True)
    app.processEvents()
    for preset in ("top", "front", "side", "iso"):
        v3d.set_camera_preset(preset)
        app.processEvents()

    # Bidirectional A/B/C slider sync from 3D widget -> QuadView
    target_ix = max(0, v3d.slider_a.maximum() // 3)
    target_iy = max(0, v3d.slider_b.maximum() // 3)
    target_iz = max(0, v3d.slider_c.maximum() // 3)
    v3d.slider_a.setValue(target_ix)
    v3d.slider_b.setValue(target_iy)
    v3d.slider_c.setValue(target_iz)
    app.processEvents()
    assert (qv._ix, qv._iy, qv._iz) == (target_ix, target_iy, target_iz)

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
        for _, (frame, _) in qv._quads.items():
            assert frame.isVisibleTo(qv)

    # Test 3D C-scan (N_y > 1) automatically switches all views to simulated 3D OCT volume
    cfg3 = get_preset("vascular_tree_3d_cscan")
    cfg3.source.n_k = 128
    cfg3.optics.n_alines = 32
    cfg3.optics.n_y = 4
    cfg3.engine.n_photons_per_aline = 32
    cfg3.engine.max_scattering_order = 1
    res3, ph3 = run_simulation(cfg3)
    win._on_finished(res3, ph3)
    assert qv._is_3d_sim()
    assert v3d._embedded is None
    qv.global_signal.setCurrentText("Structure + Flow Overlay")
    app.processEvents()
    qv.vol3d_mode.setCurrentIndex(0)  # Cube Cutaway with Structure + Flow fusion
    app.processEvents()
    shot3 = v3d.get_last_screenshot()
    assert shot3 is not None and float(shot3.std()) > 5.0

    # Regression test: clicking B-scan and C-scan uses PlotWidget.getViewBox()
    class _DummyClickEvent:
        def __init__(self, pos):
            self._pos = pos

        def scenePos(self):
            return self._pos

    win.resize(1200, 800)
    win.show()
    app.processEvents()
    b_center = qv.p_bscan.getViewBox().sceneBoundingRect().center()
    qv._on_bscan_clicked(_DummyClickEvent(b_center))
    assert (qv._ix, qv._iy, qv._iz) == v3d._slice_idx
    c_center = qv.p_cscan.getViewBox().sceneBoundingRect().center()
    qv._on_cscan_clicked(_DummyClickEvent(c_center))
    assert (qv._ix, qv._iy, qv._iz) == v3d._slice_idx

    # Export HDF5
    out_file = save_dataset_h5(res3, tmp_path / "pyvista_3d.h5")
    assert out_file.exists() and out_file.stat().st_size > 1024

    win.close()
    app.processEvents()
