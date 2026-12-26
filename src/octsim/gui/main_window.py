"""Main desktop window: collapsible ParamsPanel + simplified synced Quad-View."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event

from PySide6 import QtWidgets as W
from PySide6.QtCore import Signal

from octsim.config import SimulationConfig, get_preset, list_presets
from octsim.gui.panels.params_panel import ParamsPanel
from octsim.gui.quad_view import QuadViewWidget
from octsim.io import (
    SimulationCancelled,
    SimulationResult,
    compute_flow_volume,
    run_simulation,
    save_dataset_h5,
    save_dataset_npz,
)
from octsim.phantom import build_phantom


class MainWindow(W.QMainWindow):
    """Interactive PySide6 + pyqtgraph SIMOCT workbench with synced A/B/C/3D quad-view."""

    progressed = Signal(float, str)
    sim_finished = Signal(object, object)
    sim_cancelled = Signal()
    sim_failed = Signal(str)
    phantom_ready = Signal(object)
    flow_ready = Signal(object, str)

    def __init__(self, preset_name: str = "doppler_tilted_vessels") -> None:
        super().__init__()
        self.setWindowTitle("SIMOCT  ·  Physics-Based OCT & Doppler Monte Carlo Simulator")
        self.resize(1480, 920)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="simoct")
        self._cancel = Event()
        self._result: SimulationResult | None = None
        self._running = False

        self.progressed.connect(self._on_progress)
        self.sim_finished.connect(self._on_finished)
        self.sim_cancelled.connect(self._on_cancelled)
        self.sim_failed.connect(self._on_failed)
        self.phantom_ready.connect(self._on_phantom_ready)
        self.flow_ready.connect(self._on_flow_ready)

        cfg = get_preset(preset_name)
        self.params = ParamsPanel(cfg)
        self.params.recon_changed.connect(self._on_params_recon_changed)

        self.quad_view = QuadViewWidget()
        self.quad_view.set_flow_controls(cfg.recon.flow_method, cfg.recon.motion_corr)
        self.quad_view.flow_settings_changed.connect(self._on_quad_flow_changed)

        toolbar = self._build_toolbar(preset_name)
        self.split = W.QSplitter()
        self.split.setChildrenCollapsible(False)
        self.split.addWidget(self.params)
        self.split.addWidget(self.quad_view)
        self.split.setSizes([340, 1140])
        self.split.setStretchFactor(1, 1)

        body = W.QWidget()
        lay = W.QVBoxLayout(body)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.addWidget(toolbar)
        lay.addWidget(self.split, 1)
        self.setCentralWidget(body)

        self.status_label = W.QLabel("Ready")
        self.progress_bar = W.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setFixedWidth(220)
        self.progress_bar.setFormat("%p%")
        self.statusBar().addWidget(self.status_label, 1)
        self.statusBar().addPermanentWidget(self.progress_bar)

        # Build initial phantom preview synchronously on tiny default grid only if fast;
        # otherwise schedule off-thread so startup is instant!
        self.rebuild_phantom_preview(sync=True)

    def _build_toolbar(self, preset_name: str) -> W.QWidget:
        bar = W.QWidget()
        lay = W.QHBoxLayout(bar)
        lay.setContentsMargins(2, 2, 2, 2)

        self.toggle_params_btn = W.QPushButton("☰ Params")
        self.toggle_params_btn.setCheckable(True)
        self.toggle_params_btn.setChecked(True)
        self.toggle_params_btn.toggled.connect(self.params.setVisible)

        self.preset_combo = W.QComboBox()
        self.preset_combo.addItems(list_presets())
        self.preset_combo.setCurrentText(preset_name)
        self.preset_combo.currentTextChanged.connect(self._on_preset_selected)

        preview_btn = W.QPushButton("Preview Phantom")
        preview_btn.clicked.connect(lambda: self.rebuild_phantom_preview(sync=False))

        self.run_btn = W.QPushButton("▶  Run Simulation")
        self.run_btn.setStyleSheet("background:#1e6e68; color:white; font-weight:bold; padding:5px 14px;")
        self.run_btn.clicked.connect(self.start_simulation)

        self.cancel_btn = W.QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel.set)

        load_cfg_btn = W.QPushButton("Load Config…")
        load_cfg_btn.clicked.connect(self.load_config_dialog)
        save_cfg_btn = W.QPushButton("Save Config…")
        save_cfg_btn.clicked.connect(self.save_config_dialog)
        self.export_btn = W.QPushButton("Export…")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export_dataset_dialog)

        lay.addWidget(self.toggle_params_btn)
        lay.addSpacing(4)
        lay.addWidget(W.QLabel("Preset:"))
        lay.addWidget(self.preset_combo)
        lay.addSpacing(6)
        lay.addWidget(preview_btn)
        lay.addWidget(self.run_btn)
        lay.addWidget(self.cancel_btn)
        lay.addStretch(1)
        lay.addWidget(load_cfg_btn)
        lay.addWidget(save_cfg_btn)
        lay.addWidget(self.export_btn)
        return bar

    def _set_busy(self, busy: bool) -> None:
        self._running = busy
        self.run_btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)

    def _on_preset_selected(self, name: str) -> None:
        cfg = get_preset(name)
        self.params.load_config(cfg)
        self.quad_view.set_flow_controls(cfg.recon.flow_method, cfg.recon.motion_corr)
        self._result = None
        self.export_btn.setEnabled(False)
        self.rebuild_phantom_preview(sync=False)

    def rebuild_phantom_preview(self, sync: bool = False) -> None:
        cfg = self.params.build_config()
        if sync:
            try:
                ph = build_phantom(cfg)
                self._on_phantom_ready(ph)
            except Exception as exc:
                self.status_label.setText(f"Phantom error: {exc}")
            return

        if self._running:
            return
        self.status_label.setText("Building 3D phantom preview…")

        def _worker() -> None:
            try:
                ph = build_phantom(cfg)
                self.phantom_ready.emit(ph)
            except Exception as exc:
                self.sim_failed.emit(str(exc))

        self._executor.submit(_worker)

    def _on_phantom_ready(self, phantom) -> None:
        self.quad_view.set_phantom(phantom)
        self.status_label.setText(
            f"Phantom ready: {phantom.shape}, {len(phantom.segments)} vessel segment(s)."
        )

    def start_simulation(self) -> None:
        if self._running:
            return
        cfg = self.params.build_config()
        self._cancel.clear()
        self._set_busy(True)
        self.progress_bar.setValue(0)
        self.status_label.setText("Preparing simulation…")

        def _worker() -> None:
            try:
                res, ph = run_simulation(
                    cfg,
                    progress_cb=lambda f, msg: self.progressed.emit(f, msg),
                    cancel_event=self._cancel,
                )
                self.sim_finished.emit(res, ph)
            except SimulationCancelled:
                self.sim_cancelled.emit()
            except Exception as exc:
                self.sim_failed.emit(str(exc))

        self._executor.submit(_worker)

    def _on_progress(self, fraction: float, message: str) -> None:
        pct = max(0, min(100, int(round(100.0 * fraction))))
        self.progress_bar.setValue(pct)
        self.status_label.setText(message)

    def _on_finished(self, result: SimulationResult, phantom) -> None:
        self._result = result
        self.quad_view.set_result(result, phantom)
        self._set_busy(False)
        self.export_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        self.status_label.setText(
            f"Done: {result.complex_oct.shape[0]} B-scan(s) in {result.elapsed_s:.2f} s"
        )

    def _on_cancelled(self) -> None:
        self._set_busy(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("Simulation cancelled.")

    def _on_failed(self, err: str) -> None:
        self._set_busy(False)
        self.status_label.setText(f"Error: {err}")
        W.QMessageBox.critical(self, "SIMOCT Error", err)

    def _schedule_flow_recompute(self) -> None:
        if self._result is None or self._running:
            return
        cfg = self.params.build_config()
        res = self._result
        self._cancel.clear()
        self._set_busy(True)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"Recomputing {cfg.recon.flow_method.upper()} flow…")

        def _worker() -> None:
            try:
                fvol = compute_flow_volume(
                    res.complex_oct,
                    cfg.recon,
                    res.config.optics.scan_mode,
                    progress_cb=lambda f, msg: self.progressed.emit(f, msg),
                    cancel_event=self._cancel,
                )
                self.flow_ready.emit(fvol, cfg.recon.flow_method)
            except SimulationCancelled:
                self.sim_cancelled.emit()
            except Exception as exc:
                self.sim_failed.emit(str(exc))

        self._executor.submit(_worker)

    def _on_flow_ready(self, flow_vol, method: str) -> None:
        self.quad_view.update_flow_volume(flow_vol, method)
        self._set_busy(False)
        self.progress_bar.setValue(100)
        self.status_label.setText(f"Flow updated ({method.upper()}).")

    def _on_params_recon_changed(self) -> None:
        cfg = self.params.build_config()
        self.quad_view.set_flow_controls(cfg.recon.flow_method, cfg.recon.motion_corr)
        self._schedule_flow_recompute()

    def _on_quad_flow_changed(self, method: str, motion_corr: str) -> None:
        self.params._loading = True
        try:
            self.params.flow_method.setCurrentText(method)
            self.params.motion_corr.setCurrentText(motion_corr)
        finally:
            self.params._loading = False
        self._schedule_flow_recompute()

    def load_config_dialog(self) -> None:
        path, _ = W.QFileDialog.getOpenFileName(self, "Load Config", "", "Config (*.yaml *.yml *.json)")
        if not path:
            return
        cfg = SimulationConfig.from_json(path) if path.lower().endswith(".json") else SimulationConfig.from_yaml(path)
        self.params.load_config(cfg)
        self.quad_view.set_flow_controls(cfg.recon.flow_method, cfg.recon.motion_corr)
        self.rebuild_phantom_preview(sync=False)

    def save_config_dialog(self) -> None:
        path, _ = W.QFileDialog.getSaveFileName(self, "Save Config", "simoct_config.yaml", "YAML (*.yaml);;JSON (*.json)")
        if not path:
            return
        cfg = self.params.build_config()
        if path.lower().endswith(".json"):
            cfg.to_json(path)
        else:
            cfg.to_yaml(path)
        self.status_label.setText(f"Saved config to {path}")

    def export_dataset_dialog(self) -> None:
        if self._result is None:
            return
        path, _ = W.QFileDialog.getSaveFileName(
            self, "Export Simulated Dataset", "simoct_dataset.h5", "HDF5 (*.h5);;NumPy NPZ (*.npz)"
        )
        if not path:
            return
        if path.lower().endswith(".npz"):
            save_dataset_npz(self._result, path)
        else:
            save_dataset_h5(self._result, path)
        self.status_label.setText(f"Exported dataset to {path}")

    def closeEvent(self, event) -> None:
        self._cancel.set()
        self.quad_view.cleanup()
        self._executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)
