"""Main desktop window: collapsible ParamsPanel + Phantom/Simulation tabs + synced Quad-View."""

from __future__ import annotations

import contextlib
import json
import os
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from typing import TYPE_CHECKING

from PySide6 import QtWidgets as W
from PySide6.QtCore import QTimer, Signal

from octsim.config import SimulationConfig, get_preset, list_presets
from octsim.gui.panels.params_panel import ParamsPanel
from octsim.gui.quad_view import QuadViewWidget
from octsim.recon.provider import (
    FlowReconstructionResult,
    ProviderUnavailableError,
    ReconstructionProvider,
    create_provider,
)

if TYPE_CHECKING:
    from octsim.phantom.scene import PhantomPreview
    from octsim.simulation import SimulationResult


def _sim_config_fingerprint(cfg: SimulationConfig) -> str:
    return json.dumps(cfg.model_dump(exclude={"recon", "name"}), sort_keys=True)


def _phantom_config_fingerprint(cfg: SimulationConfig) -> str:
    fields = {
        "tissue": True,
        "flow": True,
        "source": True,
        "optics": {"surface_z_um"},
        "engine": {"seed", "n_anchor_wavelengths"},
    }
    return json.dumps(cfg.model_dump(include=fields), sort_keys=True)


class MainWindow(W.QMainWindow):
    """Interactive PySide6 + pyqtgraph octsim workbench with synced A/B/C/3D quad-view."""

    progressed = Signal(float, str)
    sim_finished = Signal(object, object)
    sim_cancelled = Signal()
    sim_failed = Signal(str)
    phantom_ready = Signal(str, object, str)
    flow_ready = Signal(object)
    provider_status_ready = Signal(object, object)
    provider_offline = Signal(str)

    def __init__(self, preset_name: str = "doppler_tilted_vessels") -> None:
        super().__init__()
        self.setWindowTitle("octsim  ·  Physics-Based OCT & Doppler Monte Carlo Simulator")
        self.resize(1480, 920)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="octsim")
        self._probe_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="octsim-probe")
        self._cancel = Event()
        self._closed = False
        self._startup_pending = True
        self._preview_future: Future | None = None
        self._result: SimulationResult | None = None
        self._phantom_obj: PhantomPreview | None = None
        self._recon_provider: ReconstructionProvider | None = None
        self._running = False

        # Config fingerprinting & caching
        self._last_phantom_fp: str | None = None
        self._last_sim_fp: str | None = None
        self._pending_phantom_fp: str | None = None
        self._pending_sim_fp: str | None = None
        self._sim_stale = False

        self._phantom_debounce = QTimer(self)
        self._phantom_debounce.setSingleShot(True)
        self._phantom_debounce.setInterval(300)
        self._phantom_debounce.timeout.connect(lambda: self.rebuild_phantom_preview(sync=False))

        self.progressed.connect(self._on_progress)
        self.sim_finished.connect(self._on_finished)
        self.sim_cancelled.connect(self._on_cancelled)
        self.sim_failed.connect(self._on_failed)
        self.phantom_ready.connect(self._on_phantom_ready)
        self.flow_ready.connect(self._on_flow_ready)
        self.provider_status_ready.connect(self._on_provider_status_ready)
        self.provider_offline.connect(self._on_provider_offline)

        cfg = get_preset(preset_name)
        self.params = ParamsPanel(cfg)
        self.params.recon_changed.connect(self._on_params_recon_changed)
        self.params.sim_params_changed.connect(self._on_sim_params_changed)
        self.params.provider_reconnect_requested.connect(self.refresh_recon_provider)
        self.params.result_cache_mib.valueChanged.connect(self._set_cache_limit)
        self.params.clear_results_btn.clicked.connect(self._clear_results)

        self.quad_view = QuadViewWidget()

        toolbar = self._build_toolbar(preset_name)
        right_pane = self._build_right_pane()

        self.split = W.QSplitter()
        self.split.setChildrenCollapsible(False)
        self.split.addWidget(self.params)
        self.split.addWidget(right_pane)
        self.split.setSizes([340, 1140])
        self.split.setStretchFactor(1, 1)

        body = W.QWidget()
        lay = W.QVBoxLayout(body)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.addWidget(toolbar)
        lay.addWidget(self.split, 1)
        self.setCentralWidget(body)

        self.status_label = W.QLabel("Preparing preview…")
        self.progress_bar = W.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setFixedWidth(220)
        self.progress_bar.setFormat("%p%")
        self.statusBar().addWidget(self.status_label, 1)
        self.statusBar().addPermanentWidget(self.progress_bar)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self._startup_pending:
            # Let Qt present the layout before import workers compete for the GIL.
            self._startup_pending = False
            QTimer.singleShot(0, self._start_preview)

    def _start_preview(self) -> None:
        if self._closed:
            return
        self.quad_view.vol3d_widget.preload(self._probe_executor)
        if self._phantom_obj is None:
            self.rebuild_phantom_preview()
        if W.QApplication.platformName() != "offscreen":
            self.refresh_recon_provider()

    def _build_toolbar(self, preset_name: str) -> W.QWidget:
        bar = W.QWidget()
        lay = W.QHBoxLayout(bar)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(6)

        self.toggle_params_btn = W.QPushButton("☰ Params")
        self.toggle_params_btn.setCheckable(True)
        self.toggle_params_btn.setChecked(True)
        self.toggle_params_btn.toggled.connect(self.params.setVisible)

        self.preset_combo = W.QComboBox()
        self.preset_combo.addItems(list_presets())
        self.preset_combo.setCurrentText(preset_name)
        self.preset_combo.currentTextChanged.connect(self._on_preset_selected)

        load_cfg_btn = W.QPushButton("Load Config…")
        load_cfg_btn.clicked.connect(self.load_config_dialog)
        save_cfg_btn = W.QPushButton("Save Config…")
        save_cfg_btn.clicked.connect(self.save_config_dialog)
        self.export_btn = W.QPushButton("Export…")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export_dataset_dialog)

        lay.addWidget(self.toggle_params_btn)
        lay.addWidget(W.QLabel("Preset:"))
        lay.addWidget(self.preset_combo)
        lay.addStretch(1)
        lay.addWidget(load_cfg_btn)
        lay.addWidget(save_cfg_btn)
        lay.addWidget(self.export_btn)
        return bar

    def _build_right_pane(self) -> W.QWidget:
        pane = W.QWidget()
        lay = W.QVBoxLayout(pane)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        tab_row = W.QHBoxLayout()
        tab_row.setContentsMargins(0, 0, 0, 0)
        tab_row.setSpacing(8)

        self.view_tabs = W.QTabBar()
        self.view_tabs.setExpanding(False)
        self.view_tabs.setDrawBase(False)
        self.view_tabs.addTab("Phantom")
        self.view_tabs.addTab("Simulation")
        self.view_tabs.setStyleSheet(
            "QTabBar::tab { background:#182433; color:#9ab0c8; padding:6px 18px; "
            "border:1px solid #2b3d54; border-bottom:none; border-top-left-radius:4px; "
            "border-top-right-radius:4px; margin-right:3px; font-weight:bold; } "
            "QTabBar::tab:selected { background:#1e6e68; color:#ffffff; border-color:#56d9c3; } "
            "QTabBar::tab:hover:!selected { background:#223447; color:#dce6f2; }"
        )
        self.view_tabs.currentChanged.connect(self._on_view_tab_changed)

        self.rerun_btn = W.QPushButton("↻ Re-run")
        self.rerun_btn.setVisible(False)
        self.rerun_btn.clicked.connect(self.start_simulation)
        self._update_rerun_btn_style()

        self.cancel_btn = W.QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel.set)

        tab_row.addWidget(self.view_tabs)
        tab_row.addStretch(1)
        tab_row.addWidget(self.rerun_btn)
        tab_row.addWidget(self.cancel_btn)

        lay.addLayout(tab_row)
        lay.addWidget(self.quad_view, 1)
        return pane

    def _update_rerun_btn_style(self) -> None:
        if self._sim_stale:
            self.rerun_btn.setText("↻ Re-run (settings changed)")
            self.rerun_btn.setStyleSheet(
                "background:#c77d19; color:#ffffff; font-weight:bold; padding:4px 12px; "
                "border:1px solid #ffd166; border-radius:4px;"
            )
        else:
            self.rerun_btn.setText("↻ Re-run")
            self.rerun_btn.setStyleSheet(
                "background:#213245; color:#c8d8ea; padding:4px 10px; "
                "border:1px solid #354a64; border-radius:4px;"
            )

    def set_recon_provider(self, provider: ReconstructionProvider | None) -> None:
        """Inject or replace the active reconstruction service provider."""
        old = self._recon_provider
        self._recon_provider = provider
        if old is not None and old is not provider:
            with contextlib.suppress(Exception):
                old.close()

    def _set_cache_limit(self, mib: int) -> None:
        if self._recon_provider is not None:
            self._recon_provider.set_result_cache_limit(mib)

    def _clear_results(self) -> None:
        from octsim.recon.result_cache import ResultCache

        try:
            ResultCache(0).clear()
        except OSError as exc:
            self.status_label.setText(f"Could not clear the result cache: {exc}")
        else:
            self.status_label.setText("Cleared local OCTLAB results.")

    def refresh_recon_provider(self) -> None:
        cfg = self.params.build_config()
        recon_cfg = cfg.recon.model_copy(deep=True)
        if self._pending_phantom_fp is None:
            self.status_label.setText(f"Connecting to recon provider '{recon_cfg.provider}'…")

        def _probe() -> None:
            prov = create_provider(recon_cfg)
            st = prov.health(timeout=0.8)
            algs = []
            if st.connected and st.provider_id != "none":
                try:
                    algs = prov.list_algorithms(timeout=2.0)
                except Exception:
                    algs = []
                if not any(a.id != "struct" for a in algs):
                    prov.close()
                    prov = create_provider(recon_cfg.model_copy(update={"provider": "none"}))
            if self._closed:
                prov.close()
            else:
                self.set_recon_provider(prov)
                self.provider_status_ready.emit(st, algs)

        self._probe_executor.submit(_probe)

    def _on_provider_status_ready(self, status, algorithms) -> None:
        if self._closed:
            return
        self.params.set_provider_catalog(status, algorithms)
        if self._running or self._pending_phantom_fp is not None:
            return
        if status.connected:
            if status.provider_id != "none" and not self.params.flow_method.isEnabled():
                self.status_label.setText("No published flow algorithms. Using local PSM.")
                if self._result is not None:
                    self.quad_view.update_flow_result(None)
            elif status.provider_id == "none":
                self.status_label.setText("Recon disabled — using local offline PSM fallback for Doppler.")
            else:
                self.status_label.setText(f"Recon ready: {status.name} ({len(algorithms)} algorithms)")
                if (
                    self._result is not None
                    and not self._running
                    and (self._result.flow_provider != status.provider_id
                         or self._result.flow_method != self.params.flow_method.currentData())
                ):
                    self._schedule_flow_recompute()
        else:
            self.status_label.setText(
                f"Recon offline ({status.endpoint}) — using local PSM fallback; start service and click Connect / Refresh in Engine tab."
            )

    def _on_provider_offline(self, msg: str) -> None:
        self._set_busy(False)
        self.progress_bar.setValue(0)
        self.status_label.setText(msg)

    def _set_busy(self, busy: bool) -> None:
        self._running = busy
        self.rerun_btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)

    def _on_view_tab_changed(self, idx: int) -> None:
        cfg = self.params.build_config()
        if idx == 0:  # Phantom
            self.rerun_btn.setVisible(False)
            self.quad_view.set_view_mode("phantom")
            ph_fp = _phantom_config_fingerprint(cfg)
            if self._phantom_obj is None or self._last_phantom_fp != ph_fp:
                self.rebuild_phantom_preview(sync=(os.environ.get("QT_QPA_PLATFORM") == "offscreen"))
            return

        # Simulation tab
        self.rerun_btn.setVisible(True)
        self.quad_view.set_view_mode("simulation")
        cur_fp = _sim_config_fingerprint(cfg)
        if self._result is not None and self._last_sim_fp == cur_fp:
            self._sim_stale = False
            self._update_rerun_btn_style()
            if self.quad_view._result is not self._result:
                self.quad_view.set_result(self._result, self._phantom_obj)
            self.status_label.setText("Showing cached simulation (settings unchanged).")
        else:
            self.start_simulation()

    def _on_sim_params_changed(self) -> None:
        if self.view_tabs.currentIndex() == 0:
            if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
                self._phantom_debounce.start()
        else:
            cur_fp = _sim_config_fingerprint(self.params.build_config())
            self._sim_stale = self._result is None or cur_fp != self._last_sim_fp
            self._update_rerun_btn_style()

    def _apply_loaded_config(self, cfg: SimulationConfig) -> None:
        self.params.load_config(cfg)
        self._result = None
        self._last_sim_fp = None
        self._last_phantom_fp = None
        self._sim_stale = False
        self._update_rerun_btn_style()
        self.quad_view.clear_result(reset_cursor=True)
        self.export_btn.setEnabled(False)
        if self.view_tabs.currentIndex() != 0:
            self.view_tabs.blockSignals(True)
            self.view_tabs.setCurrentIndex(0)
            self.view_tabs.blockSignals(False)
            self.rerun_btn.setVisible(False)
            self.quad_view.set_view_mode("phantom")
        self.rebuild_phantom_preview(sync=(os.environ.get("QT_QPA_PLATFORM") == "offscreen"))

    def _on_preset_selected(self, name: str) -> None:
        self._apply_loaded_config(get_preset(name))

    def rebuild_phantom_preview(self, sync: bool = False) -> None:
        if self._closed or self._running:
            return
        cfg = self.params.build_config()
        ph_fp = _phantom_config_fingerprint(cfg)
        if not sync and ph_fp == self._pending_phantom_fp:
            return
        if self._preview_future is not None:
            self._preview_future.cancel()
        self._pending_phantom_fp = ph_fp
        self.status_label.setText("Building 3D phantom preview…")

        def _worker() -> None:
            try:
                from octsim.phantom.scene import build_phantom_preview

                ph = build_phantom_preview(cfg)
            except Exception as exc:
                self.phantom_ready.emit(ph_fp, None, str(exc))
            else:
                self.phantom_ready.emit(ph_fp, ph, "")

        if sync:
            _worker()
        else:
            self._preview_future = self._executor.submit(_worker)

    def _on_phantom_ready(self, fingerprint: str, phantom, error: str) -> None:
        if self._closed or fingerprint != self._pending_phantom_fp:
            return
        self._pending_phantom_fp = None
        cfg = self.params.build_config()
        if fingerprint != _phantom_config_fingerprint(cfg):
            return
        if error:
            self.status_label.setText(f"Phantom error: {error}")
            return
        self._phantom_obj = phantom
        self._last_phantom_fp = fingerprint
        self.quad_view.set_phantom(phantom, source_cfg=cfg.source)
        self.status_label.setText(
            f"Phantom ready: {phantom.shape}, {len(phantom.segments)} vessel segment(s)."
        )

    def start_simulation(self) -> None:
        if self._running:
            return
        cfg = self.params.build_config()
        self._pending_sim_fp = _sim_config_fingerprint(cfg)
        self._phantom_debounce.stop()
        self._pending_phantom_fp = None
        if self._preview_future is not None:
            self._preview_future.cancel()
        self._cancel.clear()
        self._set_busy(True)
        self.progress_bar.setValue(0)
        self.status_label.setText("Preparing simulation…")

        def _worker() -> None:
            from octsim.io import SimulationCancelled, run_simulation

            try:
                res, ph = run_simulation(
                    cfg,
                    provider=self._recon_provider,
                    require_provider=False,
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
        self._phantom_obj = phantom
        self._last_sim_fp = self._pending_sim_fp or _sim_config_fingerprint(result.config)
        self._last_phantom_fp = _phantom_config_fingerprint(result.config)
        self._pending_sim_fp = None
        self._pending_phantom_fp = None
        self._sim_stale = False
        self._update_rerun_btn_style()

        if self.view_tabs.currentIndex() == 1:
            self.quad_view.set_view_mode("simulation")
        self.quad_view.set_result(result, phantom)
        self._set_busy(False)
        self.export_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        if result.flow_volume is None:
            self.status_label.setText(
                f"Done: {result.complex_oct.shape[0]} B-scan(s) in {result.elapsed_s:.2f} s "
                "(offline PSM fallback for Doppler)"
            )
        else:
            self.status_label.setText(
                f"Done: {result.complex_oct.shape[0]} B-scan(s) in {result.elapsed_s:.2f} s"
            )

        if result.ms_warning:
            self.status_label.setText(f"{self.status_label.text()} · {result.ms_warning}")

    def _on_cancelled(self) -> None:
        self._pending_sim_fp = None
        self._set_busy(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("Simulation cancelled.")
        if self._result is None and self.view_tabs.currentIndex() == 1:
            self.view_tabs.setCurrentIndex(0)

    def _on_failed(self, err: str) -> None:
        self._pending_sim_fp = None
        self._set_busy(False)
        self.status_label.setText(f"Error: {err}")
        W.QMessageBox.critical(self, "octsim Error", err)

    def _schedule_flow_recompute(self) -> None:
        if self._result is None or self._running:
            return
        cfg = self.params.build_config()
        res = self._result
        self._pending_flow_config = cfg.recon.model_copy(deep=True)
        self._cancel.clear()
        self._set_busy(True)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"Recomputing {cfg.recon.flow_method.upper()} flow…")

        def _worker() -> None:
            from octsim.io import SimulationCancelled, compute_flow_volume

            try:
                fres = compute_flow_volume(
                    res.complex_oct,
                    cfg.recon,
                    res.config.optics.scan_mode,
                    n_bscan_repeats=res.config.optics.n_bscan_repeats,
                    y_um=res.y_um,
                    provider=self._recon_provider,
                    interferogram=res.interferogram,
                    progress_cb=lambda f, msg: self.progressed.emit(f, msg),
                    cancel_event=self._cancel,
                )
                self.flow_ready.emit(fres)
            except SimulationCancelled:
                self.sim_cancelled.emit()
            except ProviderUnavailableError:
                self.provider_offline.emit(
                    f"Recon service unavailable at {cfg.recon.provider_endpoint} — using local PSM fallback."
                )
            except Exception as exc:
                self.sim_failed.emit(str(exc))

        self._executor.submit(_worker)

    def _on_flow_ready(self, flow_res: FlowReconstructionResult | None) -> None:
        if self._result is not None and flow_res is not None:
            self._result.config.recon = self._pending_flow_config
        self.quad_view.update_flow_result(flow_res)
        self._set_busy(False)
        self.progress_bar.setValue(100)
        if flow_res is None:
            self.status_label.setText("Flow reconstruction disabled — using local offline PSM fallback.")
        elif flow_res.cached:
            self.status_label.setText(f"Loaded {flow_res.algorithm} from the local result cache.")
        else:
            self.status_label.setText(
                f"Flow updated via {flow_res.provider_id} ({flow_res.algorithm}, {flow_res.elapsed_ms} ms)."
            )

    def _on_params_recon_changed(self) -> None:
        self._schedule_flow_recompute()

    def load_config_dialog(self) -> None:
        path, _ = W.QFileDialog.getOpenFileName(self, "Load Config", "", "Config (*.yaml *.yml *.json)")
        if not path:
            return
        cfg = SimulationConfig.from_json(path) if path.lower().endswith(".json") else SimulationConfig.from_yaml(path)
        self._apply_loaded_config(cfg)

    def save_config_dialog(self) -> None:
        path, _ = W.QFileDialog.getSaveFileName(self, "Save Config", "octsim_config.yaml", "YAML (*.yaml);;JSON (*.json)")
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
            self, "Export Simulated Dataset", "octsim_dataset.h5", "HDF5 (*.h5);;NumPy NPZ (*.npz)"
        )
        if not path:
            return
        if path.lower().endswith(".npz"):
            from octsim.io import save_dataset_npz

            save_dataset_npz(self._result, path)
        else:
            from octsim.io import save_dataset_h5

            save_dataset_h5(self._result, path)
        self.status_label.setText(f"Exported dataset to {path}")

    def closeEvent(self, event) -> None:
        self._closed = True
        self._cancel.set()
        self._phantom_debounce.stop()
        self.quad_view.cleanup()
        if self._recon_provider is not None:
            with contextlib.suppress(Exception):
                self._recon_provider.close()
            self._recon_provider = None
        self._probe_executor.shutdown(wait=False, cancel_futures=True)
        self._executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)
