"""Headless Qt tests for the simplified synced Quad-View SIMOCT workbench."""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets as W

from octsim.config import get_preset
from octsim.gui.app import configure_app
from octsim.gui.main_window import MainWindow
from octsim.io import run_simulation, save_dataset_h5


def test_gui_quad_view_sync_and_dropdowns(tmp_path):
    app = W.QApplication.instance() or W.QApplication([])
    configure_app(app)

    win = MainWindow()
    qv = win.quad_view
    assert qv._phantom is not None
    assert not hasattr(win, "tabs")

    # Run a fast simulation with monotonic progress tracking
    cfg = get_preset("doppler_tilted_vessels")
    cfg.source.n_k = 128
    cfg.optics.n_alines = 64
    cfg.engine.n_photons_per_aline = 64
    cfg.engine.max_scattering_order = 2

    updates: list[tuple[float, str]] = []
    res, ph = run_simulation(cfg, progress_cb=lambda f, m: updates.append((f, m)))
    assert len(updates) >= 5
    fracs = [u[0] for u in updates]
    assert fracs[0] < 0.2
    assert any(0.15 < f < 0.95 for f in fracs)
    assert fracs[-1] == 1.0
    assert all(a <= b for a, b in zip(fracs, fracs[1:]))
    assert res.flow_volume is not None and res.flow_volume.shape == res.complex_oct.shape

    win._on_finished(res, ph)
    assert win.export_btn.isEnabled()

    # Global signal sync updates all 4 quadrants together
    for sig in ("Phase (rad)", "Doppler / Flow", "Ground Truth", "Intensity (dB)"):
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

    # Exercise C-scan modes (Depth Section, MIP, AIP)
    for mode_idx in (0, 1, 2):
        qv.cscan_mode.setCurrentIndex(mode_idx)
        app.processEvents()

    # Exercise 3D modes (MIP, Alpha, Ortho-Slices) and check speed
    for mode_idx in (0, 1, 2):
        t0 = time.perf_counter()
        qv.vol3d_mode.setCurrentIndex(mode_idx)
        app.processEvents()
        assert (time.perf_counter() - t0) < 5.0  # includes first-call Numba JIT

    # Export HDF5 dataset reusing precomputed flow volume
    out_file = save_dataset_h5(res, tmp_path / "quad_export.h5")
    assert out_file.exists() and out_file.stat().st_size > 1024

    win.close()
    app.processEvents()
