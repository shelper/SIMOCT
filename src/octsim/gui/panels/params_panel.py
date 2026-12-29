"""Tabbed simulation parameter editor synchronized with SimulationConfig."""

from __future__ import annotations

from typing import Any

from PySide6 import QtWidgets as W
from PySide6.QtCore import Qt, Signal

from octsim.config.schema import (
    ExplicitVesselConfig,
    SimulationConfig,
)
from octsim.gui.widgets import (
    make_combo,
    make_double_spin,
    make_int_spin,
    make_scrollable,
    make_section,
)
from octsim.recon.provider import AlgorithmDescriptor, ProviderStatus, list_providers


class ParamsPanel(W.QWidget):
    """Grouped tabbed parameter dock with live derived optics readouts."""

    recon_changed = Signal()
    sim_params_changed = Signal()
    provider_reconnect_requested = Signal()

    def __init__(self, config: SimulationConfig, parent: W.QWidget | None = None) -> None:
        super().__init__(parent)
        self._loading = False
        self._base_config = config.model_copy(deep=True)
        self._alg_catalog: dict[str, AlgorithmDescriptor] = {}
        self._dyn_widgets: dict[str, tuple[str, W.QWidget]] = {}
        self._preferred_flow_method: str = ""

        root = W.QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)

        self.tabs = W.QTabWidget()
        root.addWidget(self.tabs, 1)

        self._build_source_optics_tab()
        self._build_tissue_tab()
        self._build_flow_tab()
        self._build_motion_tab()
        self._build_engine_recon_tab()

        self.readout_label = W.QLabel()
        self.readout_label.setWordWrap(True)
        self.readout_label.setStyleSheet(
            "background:#0e1723; border:1px solid #2b3d54; border-radius:4px; padding:6px; color:#9bd8ce;"
        )
        root.addWidget(self.readout_label)

        self._wire_sim_dirty_signals()
        self.load_config(config)

    # --- Tab 1: Source & Optics ---
    def _build_source_optics_tab(self) -> None:
        w = W.QWidget()
        lay = W.QVBoxLayout(w)

        s_box, s_form = make_section("Light Source & Interferometer")
        self.lam0 = make_double_spin(1310, 400, 3000, 10, 1, " nm")
        self.bw = make_double_spin(100, 5, 500, 5, 1, " nm")
        self.spec_shape = make_combo(["gaussian", "super_gaussian", "lorentzian"])
        self.n_k = make_int_spin(512, 64, 16384, 64)
        self.domain = make_combo(["k_linear", "lambda_linear"])
        self.rolloff = make_double_spin(6.0, 0.0, 100.0, 0.1, 6, " dB/mm")
        self.beta2 = make_double_spin(0.0, -5000.0, 5000.0, 50.0, 0, " fs²")
        self.snr_db = make_double_spin(35.0, 0.0, 120.0, 1.0, 1, " dB")
        self.balanced = W.QCheckBox("Balanced detection")
        self.balanced.setChecked(True)
        s_form.addRow("Center λ₀:", self.lam0)
        s_form.addRow("Bandwidth Δλ:", self.bw)
        s_form.addRow("Spectrum:", self.spec_shape)
        s_form.addRow("Spectral pts Nk:", self.n_k)
        s_form.addRow("Domain:", self.domain)
        s_form.addRow("Roll-off:", self.rolloff)
        s_form.addRow("Dispersion β₂:", self.beta2)
        self.detector_mode = make_combo(["relative", "physical"])
        self.detector_mode.setToolTip("Relative sets SNR per B-scan. Physical keeps arm powers and detector settings fixed.")
        s_form.addRow("Detector mode", self.detector_mode)
        s_form.addRow("Target SNR:", self.snr_db)
        s_form.addRow(self.balanced)
        lay.addWidget(s_box)

        self.detector_box, detector_form = make_section("Fixed detector settings")
        self.detector_controls = {}
        for key, label in (
            ("sample_power", "Sample power"),
            ("reference_power", "Reference power"),
            ("gain", "Gain per power unit"),
            ("offset", "Output offset"),
            ("read_noise_std", "Read noise SD"),
            ("shot_variance_per_power", "Shot variance per power unit"),
            ("rin_level", "Residual RIN fraction"),
        ):
            spin = make_double_spin(0.0, -1e12 if key == "offset" else 0.0, 1e12, 0.01, 9)
            if key == "gain":
                spin.setMinimum(1e-9)
            self.detector_controls[key] = spin
            detector_form.addRow(label, spin)
        self.detector_box.setToolTip("Use the same power units per spectral bin for both arms. Noise is in output units.")
        lay.addWidget(self.detector_box)
        self.detector_mode.currentTextChanged.connect(self._on_detector_mode_changed)

        o_box, o_form = make_section("Beam Optics & Scanning")
        self.waist = make_double_spin(10.0, 1.0, 100.0, 0.5, 1, " µm")
        self.z_focus = make_double_spin(320.0, 0.0, 2000.0, 10.0, 0, " µm")
        self.scan_rate = make_double_spin(40.0, 1.0, 500.0, 5.0, 1, " kHz")
        self.exposure_us = make_double_spin(0, 0, 1000, 0.5, 6, " µs")
        self.exposure_us.setToolTip("Zero selects instantaneous acquisition or configured swept sample times.")
        self.exposure_samples = make_int_spin(5, 1, 128, 1)
        self.beam_motion = make_combo(["stepped", "continuous"])
        self.flyback_duty = make_double_spin(0.8, 0.050001, 1, 0.05, 6)
        self.sweep_nodes = make_int_spin(8, 2, 16384, 1)
        self.sweep_nodes.setToolTip("Used with source.sample_offsets_s. Set to Nk for exact sample times.")
        self.oversampling = make_double_spin(4.0, 0.5, 40.0, 0.5, 1, "×")
        self.fov_x = make_double_spin(900.0, 50.0, 5000.0, 50.0, 0, " µm")
        self.n_alines = make_int_spin(256, 8, 8192, 32)
        self.scan_mode = make_combo(["bscan_doppler", "bm_scan_octa", "cscan_3d"])
        self.n_repeats = make_int_spin(1, 1, 32, 1)
        self.inter_dt = make_double_spin(5.0, 0.2, 100.0, 0.5, 1, " ms")
        self.n_y = make_int_spin(1, 1, 512, 4)
        self.n_y.setToolTip(
            "Number of slow-axis Y B-scan frames: Ny=1 is a single 2D B-scan at y=0; "
            "Ny>1 simulates a full 3D C-scan spanning the full phantom Y size."
        )
        self.scan_mode.currentTextChanged.connect(self._on_scan_mode_changed)
        self.n_y.valueChanged.connect(self._on_ny_changed)
        o_form.addRow("Beam waist w₀:", self.waist)
        o_form.addRow("Focal depth:", self.z_focus)
        o_form.addRow("Scan rate fA:", self.scan_rate)
        o_form.addRow("Beam motion", self.beam_motion)
        o_form.addRow("Exposure", self.exposure_us)
        o_form.addRow("Exposure samples", self.exposure_samples)
        o_form.addRow("Sweep nodes", self.sweep_nodes)
        o_form.addRow("Scan duty cycle", self.flyback_duty)
        o_form.addRow("Oversampling:", self.oversampling)
        o_form.addRow("FOV x:", self.fov_x)
        o_form.addRow("A-lines Nx:", self.n_alines)
        o_form.addRow("Scan mode:", self.scan_mode)
        o_form.addRow("B-scan repeats:", self.n_repeats)
        o_form.addRow("Inter-B-scan ΔT:", self.inter_dt)
        o_form.addRow("C-scan frames Ny:", self.n_y)
        lay.addWidget(o_box)
        lay.addStretch(1)

        for sb in (self.lam0, self.bw, self.waist, self.z_focus, self.scan_rate, self.fov_x, self.oversampling):
            sb.valueChanged.connect(self._update_readouts)
        self.n_alines.valueChanged.connect(self._update_readouts)

        self.tabs.addTab(make_scrollable(w), "Source")

    def _on_detector_mode_changed(self, mode: str) -> None:
        self.snr_db.setEnabled(mode == "relative")
        self.detector_box.setVisible(mode == "physical")

    # --- Tab 2: Tissue & Heterogeneity ---
    def _build_tissue_tab(self) -> None:
        w = W.QWidget()
        lay = W.QVBoxLayout(w)
        t_box, t_form = make_section("3D Turbid Tissue Grid")
        self.nz = make_int_spin(140, 32, 512, 8)
        self.ny = make_int_spin(32, 4, 256, 4)
        self.nx = make_int_spin(200, 32, 512, 8)
        self.dz = make_double_spin(5.0, 1.0, 50.0, 0.25, 2, " µm")
        self.dy = make_double_spin(10.0, 1.0, 50.0, 0.25, 2, " µm")
        self.dx = make_double_spin(5.0, 1.0, 50.0, 0.25, 2, " µm")
        grid_tip = (
            "3D phantom tissue voxel grid (Nz, Ny, Nx) × (dz, dy, dx) in µm — "
            "defines the physical tissue volume & geometry resolution (independent of OCT A-line/B-scan count)."
        )
        for sp in (self.nz, self.ny, self.nx, self.dz, self.dy, self.dx):
            sp.setToolTip(grid_tip)
        t_form.addRow("Grid Nz:", self.nz)
        t_form.addRow("Grid Ny:", self.ny)
        t_form.addRow("Grid Nx:", self.nx)
        t_form.addRow("Voxel dz:", self.dz)
        t_form.addRow("Voxel dy:", self.dy)
        t_form.addRow("Voxel dx:", self.dx)
        lay.addWidget(t_box)

        h_box, h_form = make_section("Heterogeneity (3D GRF)")
        self.het_level = make_double_spin(0.30, 0.0, 1.0, 0.05, 2)
        self.het_corr = make_double_spin(25.0, 2.0, 200.0, 5.0, 1, " µm")
        self.surf_rough = make_double_spin(4.0, 0.0, 50.0, 0.5, 1, " µm")
        self.interface_rms = make_double_spin(0.0, 0.0, 1e6, 0.01, 6, " µm")
        self.interface_rms.setToolTip(
            "RMS height variation within the optical spot. Reduces coherent Fresnel returns at tissue "
            "and vessel boundaries. Use 0 for smooth reflectors."
        )
        self.ri_std = make_double_spin(0.004, 0.0, 0.05, 0.001, 4)
        h_form.addRow("Heterogeneity η:", self.het_level)
        h_form.addRow("Corr. length:", self.het_corr)
        h_form.addRow("Layer undulation", self.surf_rough)
        h_form.addRow("Interface RMS", self.interface_rms)
        h_form.addRow("RI fluct. std:", self.ri_std)
        lay.addWidget(h_box)
        lay.addStretch(1)
        self.tabs.addTab(make_scrollable(w), "Tissue")

    # --- Tab 3: Vessels & Flow ---
    def _build_flow_tab(self) -> None:
        w = W.QWidget()
        lay = W.QVBoxLayout(w)

        b_box, b_form = make_section("Blood Optical Properties")
        self.blood_mus = make_double_spin(6.0, 0.0, 80.0, 0.5, 1, " /mm")
        self.blood_mua = make_double_spin(0.45, 0.0, 20.0, 0.05, 2, " /mm")
        self.blood_diff = make_double_spin(10.0, 0.0, 200.0, 2.0, 1, " µm²/s")
        self.blood_rho = make_double_spin(1.0e-3, 0.0, 0.05, 1e-4, 4, " /µm³")
        b_form.addRow("μs (override):", self.blood_mus)
        b_form.addRow("μa:", self.blood_mua)
        b_form.addRow("Diffusion D:", self.blood_diff)
        b_form.addRow("Density ρ:", self.blood_rho)
        lay.addWidget(b_box)

        s_box, s_form = make_section("Stochastic Vessels")
        self.stoch_en = W.QCheckBox("Enable stochastic vessels")
        self.stoch_n = make_int_spin(8, 1, 100, 1)
        self.stoch_loc = make_combo(["uniform", "poisson_disk", "layered_depth"])
        self.stoch_rdist = make_combo(["fixed", "uniform", "lognormal", "gamma"])
        self.stoch_rmean = make_double_spin(28.0, 3.0, 150.0, 2.0, 1, " µm")
        self.stoch_odist = make_combo(["fixed", "uniform_range", "von_mises_fisher", "isotropic_3d"])
        self.stoch_doppler = make_double_spin(75.0, 0.0, 180.0, 5.0, 1, "°")
        self.stoch_kappa = make_double_spin(4.0, 0.0, 50.0, 0.5, 1)
        self.stoch_vdist = make_combo(["fixed", "uniform", "lognormal", "murray_coupled"])
        self.stoch_vmean = make_double_spin(5.0, 0.1, 100.0, 0.5, 1, " mm/s")
        s_form.addRow(self.stoch_en)
        s_form.addRow("Count:", self.stoch_n)
        s_form.addRow("Location dist:", self.stoch_loc)
        s_form.addRow("Radius dist:", self.stoch_rdist)
        s_form.addRow("Radius mean:", self.stoch_rmean)
        s_form.addRow("Orient. dist:", self.stoch_odist)
        s_form.addRow("Mean Doppler θ:", self.stoch_doppler)
        s_form.addRow("VMF κ:", self.stoch_kappa)
        s_form.addRow("Velocity dist:", self.stoch_vdist)
        s_form.addRow("Velocity mean:", self.stoch_vmean)
        lay.addWidget(s_box)

        t_box, t_form = make_section("Procedural Vascular Tree (Murray)")
        self.tree_en = W.QCheckBox("Enable 3D branching vascular tree")
        self.tree_r = make_double_spin(45.0, 5.0, 150.0, 2.0, 1, " µm")
        self.tree_v = make_double_spin(8.0, 0.2, 100.0, 0.5, 1, " mm/s")
        self.tree_depth = make_int_spin(3, 1, 6, 1)
        self.tree_ang = make_double_spin(30.0, 10.0, 75.0, 2.0, 1, "°")
        self.tree_tort = make_double_spin(0.15, 0.0, 0.8, 0.05, 2)
        t_form.addRow(self.tree_en)
        t_form.addRow("Root radius:", self.tree_r)
        t_form.addRow("Root velocity:", self.tree_v)
        t_form.addRow("Branch depth:", self.tree_depth)
        t_form.addRow("Branch angle:", self.tree_ang)
        t_form.addRow("Tortuosity:", self.tree_tort)
        lay.addWidget(t_box)

        e_box, e_form = make_section("External 3D Model (.swc / .json / volume)")
        self.ext_en = W.QCheckBox("Load external 3D model")
        self.ext_kind = make_combo(["centerline_swc", "centerline_json", "labeled_volume", "manifest"])
        self.ext_path = W.QLineEdit()
        btn_pick = W.QPushButton("Browse…")
        btn_pick.clicked.connect(self._browse_external)
        path_row = W.QHBoxLayout()
        path_row.addWidget(self.ext_path, 1)
        path_row.addWidget(btn_pick)
        self.ext_vel_path = W.QLineEdit()
        e_form.addRow(self.ext_en)
        e_form.addRow("Format:", self.ext_kind)
        e_form.addRow("Model file:", path_row)
        e_form.addRow("Vel. file (opt):", self.ext_vel_path)
        lay.addWidget(e_box)

        ev_box, ev_lay = make_section("Explicit Vessels")
        self.vessel_table = W.QTableWidget(0, 5)
        self.vessel_table.setHorizontalHeaderLabels(["x (µm)", "z (µm)", "R (µm)", "θ (°)", "v (mm/s)"])
        self.vessel_table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.vessel_table.setMinimumHeight(110)
        ev_lay.addRow(self.vessel_table)
        btn_row = W.QHBoxLayout()
        b_add = W.QPushButton("+ Add")
        b_del = W.QPushButton("− Remove")
        b_add.clicked.connect(self._add_vessel_row)
        b_del.clicked.connect(self._del_vessel_row)
        btn_row.addWidget(b_add)
        btn_row.addWidget(b_del)
        ev_lay.addRow(btn_row)
        lay.addWidget(ev_box)
        lay.addStretch(1)
        self.tabs.addTab(make_scrollable(w), "Flow")

    # --- Tab 4: Motion Artifacts ---
    def _build_motion_tab(self) -> None:
        w = W.QWidget()
        lay = W.QVBoxLayout(w)
        track, form = make_section("Rigid sample trajectory")
        self.pose_csv = W.QLineEdit()
        self.pose_csv.setPlaceholderText("Optional CSV overrides motion artifacts")
        choose = W.QPushButton("Browse…")
        choose.clicked.connect(self._browse_pose)
        form.addRow(self.pose_csv, choose)
        self.pivot = [make_double_spin(0, -1e9, 1e9, 1, 6, " µm") for _ in range(3)]
        for axis, spin in zip("XYZ", self.pivot, strict=True):
            form.addRow(f"Pivot {axis}", spin)
        lay.addWidget(track)
        m_box, m_form = make_section("Bulk Tissue Motion Artifacts")
        self.mot_en = W.QCheckBox("Enable motion artifacts")
        self.mot_resp_amp = make_double_spin(1.0, 0.0, 50.0, 0.5, 2, " µm")
        self.mot_resp_hz = make_double_spin(0.25, 0.05, 5.0, 0.05, 2, " Hz")
        self.mot_card_amp = make_double_spin(0.5, 0.0, 20.0, 0.2, 2, " µm")
        self.mot_card_hz = make_double_spin(1.2, 0.2, 5.0, 0.1, 2, " Hz")
        self.mot_z_drift = make_double_spin(0.0, -200.0, 200.0, 5.0, 1, " µm/s")
        self.mot_vib = make_double_spin(0.0, 0.0, 5.0, 0.05, 3, " µm")
        self.mot_sacc_rate = make_double_spin(0.0, 0.0, 20.0, 0.5, 1, " Hz")
        self.mot_sacc_amp = make_double_spin(15.0, 0.0, 200.0, 2.0, 1, " µm")
        self.mot_jitter = make_double_spin(0.0, 0.0, 2.0, 0.02, 3, " rad")
        m_form.addRow(self.mot_en)
        m_form.addRow("Resp. amp:", self.mot_resp_amp)
        m_form.addRow("Resp. freq:", self.mot_resp_hz)
        m_form.addRow("Cardiac amp:", self.mot_card_amp)
        m_form.addRow("Cardiac freq:", self.mot_card_hz)
        m_form.addRow("Axial drift:", self.mot_z_drift)
        m_form.addRow("Vibration std:", self.mot_vib)
        m_form.addRow("Microsacc. rate:", self.mot_sacc_rate)
        m_form.addRow("Microsacc. amp:", self.mot_sacc_amp)
        m_form.addRow("Phase jitter:", self.mot_jitter)
        lay.addWidget(m_box)
        lay.addStretch(1)
        self.tabs.addTab(make_scrollable(w), "Motion")

    # --- Tab 5: Engine & Flow Preview ---
    def _build_engine_recon_tab(self) -> None:
        w = W.QWidget()
        lay = W.QVBoxLayout(w)

        e_box, e_form = make_section("Full-Wave MC Engine")
        self.n_photons = make_int_spin(400, 16, 20000, 50)
        self.max_order = make_int_spin(6, 1, 24, 1)
        self.n_anchors = make_int_spin(1, 1, 17, 2)
        self.fresnel = W.QCheckBox("Coherent Fresnel reflections")
        self.fresnel.setToolTip(
            "Treat label changes as optically sharp interfaces at normal incidence. "
            "Leave off for tissue labels that represent bulk properties only."
        )
        self.fresnel.toggled.connect(self.interface_rms.setEnabled)
        self.interface_rms.setEnabled(False)
        self.dynamic_ms = W.QCheckBox("Moving MS collisions (short lags)")
        self.dynamic_ms.setToolTip("First-order phase model. Large particle displacements can invalidate the path approximation.")
        self.sep_ss_ms = W.QCheckBox("Separate SS / MS signals")
        self.seed = make_int_spin(42, 0, 999999, 1)
        e_form.addRow("Photons / A-line:", self.n_photons)
        e_form.addRow("Max scat. order:", self.max_order)
        e_form.addRow("Spectral anchors:", self.n_anchors)
        e_form.addRow(self.fresnel)
        e_form.addRow(self.sep_ss_ms)
        e_form.addRow(self.dynamic_ms)
        e_form.addRow("Random seed:", self.seed)
        self.field_gains = {}
        for component, label in (("ss", "SS"), ("ms", "MS"), ("interface", "Interface")):
            spin = make_double_spin(1.0, 0.0, 1e6, 0.05, 8)
            self.field_gains[component + "_field_gain"] = spin
            e_form.addRow(label + " field gain", spin)
        lay.addWidget(e_box)

        r_box, r_form = make_section("Reconstruction Service Provider")
        self.provider_combo = make_combo(list_providers())
        self.provider_endpoint = W.QLineEdit("127.0.0.1:50051")
        self.provider_endpoint.setPlaceholderText("host:port, grpc://..., or unix:///...")
        self.provider_endpoint.returnPressed.connect(self.provider_reconnect_requested.emit)
        self.connect_btn = W.QPushButton("Connect / Refresh")
        self.connect_btn.clicked.connect(self.provider_reconnect_requested.emit)
        self.provider_status_label = W.QLabel("Not checked")
        self.provider_status_label.setWordWrap(True)
        self.provider_status_label.setStyleSheet("color:#9ab0c8;")

        self.flow_method = W.QComboBox()
        self.flow_method.setEditable(False)
        self.flow_method.addItem("Local PSM (server offline)", userData="")
        self.flow_method.setEnabled(False)
        self.flow_method.setToolTip("Algorithms are populated dynamically from the connected reconstruction server")

        self.dynamic_params_container = W.QWidget()
        self.dynamic_params_layout = W.QFormLayout(self.dynamic_params_container)
        self.dynamic_params_layout.setContentsMargins(0, 4, 0, 0)

        r_form.addRow("Provider:", self.provider_combo)
        r_form.addRow("Endpoint:", self.provider_endpoint)
        r_form.addRow(self.connect_btn)
        r_form.addRow("Status:", self.provider_status_label)
        cache_row = W.QHBoxLayout()
        self.result_cache_mib = make_int_spin(512, 0, 1048576, 64)
        self.result_cache_mib.setSuffix(" MiB")
        self.result_cache_mib.setSpecialValueText("Off")
        self.result_cache_mib.setKeyboardTracking(False)
        self.result_cache_mib.setToolTip("Local OCTLAB results. The oldest saved results are removed first.")
        self.clear_results_btn = W.QPushButton("Clear cache")
        cache_row.addWidget(self.result_cache_mib)
        cache_row.addWidget(self.clear_results_btn)
        r_form.addRow("Result cache:", cache_row)
        r_form.addRow("Algorithm:", self.flow_method)
        self.algorithm_description = W.QLabel()
        self.algorithm_description.setTextFormat(Qt.PlainText)
        self.algorithm_description.setWordWrap(True)
        self.algorithm_description.setStyleSheet("color:#9bd8ce; padding:3px;")
        r_form.addRow(self.algorithm_description)
        r_form.addRow(self.dynamic_params_container)
        lay.addWidget(r_box)
        lay.addStretch(1)

        self.provider_combo.currentTextChanged.connect(self._on_provider_combo_changed)
        self.flow_method.currentTextChanged.connect(self._on_alg_selection_changed)

        self.tabs.addTab(make_scrollable(w), "Engine")

    def _on_provider_combo_changed(self, _text: str) -> None:
        if not self._loading:
            self.provider_reconnect_requested.emit()

    def _on_alg_selection_changed(self) -> None:
        if self._loading or not self.flow_method.isEnabled():
            return
        alg_id = str(self.flow_method.currentData() or "").strip()
        if not alg_id:
            return
        self._preferred_flow_method = alg_id
        self._rebuild_dynamic_params(alg_id, {})
        self._emit_recon_changed()

    def set_provider_catalog(self, status: ProviderStatus, algorithms: list[AlgorithmDescriptor]) -> None:
        """Update provider status indicator, server-provided algorithm dropdown, and dynamic parameter form."""
        if status.connected:
            color = "#56d9c3" if status.provider_id != "none" else "#b6c6d9"
            ver = f" v{status.version}" if status.version else ""
            cnt = f" · {len(algorithms)} algs" if status.provider_id != "none" else ""
            self.provider_status_label.setText(f"Connected{ver}{cnt}\n{status.detail}")
            self.provider_status_label.setStyleSheet(f"color:{color};")
        else:
            self.provider_status_label.setText(f"Offline ({status.endpoint}): {status.detail}")
            self.provider_status_label.setStyleSheet("color:#ff8585;")

        filtered = [a for a in algorithms if a.id != "struct"]
        self._alg_catalog = {a.id: a for a in filtered}
        self._loading = True
        try:
            self.flow_method.clear()
            if status.connected and status.provider_id != "none" and filtered:
                for a in filtered:
                    self.flow_method.addItem(a.id, userData=a.id)
                    idx = self.flow_method.count() - 1
                    bm_note = " [BM-scan OCTA: requires repeated B-scans]" if a.multi_bscan else ""
                    self.flow_method.setItemData(idx, f"{a.label} — {a.description}{bm_note}", role=3)  # ToolTipRole
                self.flow_method.setEnabled(True)
                target = self._preferred_flow_method if self._preferred_flow_method in self._alg_catalog else filtered[0].id
                match_idx = self.flow_method.findData(target)
                if match_idx >= 0:
                    self.flow_method.setCurrentIndex(match_idx)
                    self._preferred_flow_method = target
            else:
                placeholder = "Local PSM (provider='none')" if status.provider_id == "none" else "Local PSM (server offline)"
                self.algorithm_description.clear()
                if status.connected and status.provider_id != "none":
                    placeholder = "Local PSM (no published flow algorithms)"
                    self.algorithm_description.setText("Mark a flow algorithm Stable in OCTLAB, then click Connect / Refresh.")
                self.flow_method.addItem(placeholder, userData="")
                self.flow_method.setEnabled(False)
        finally:
            self._loading = False

        if self.flow_method.isEnabled():
            alg_id = str(self.flow_method.currentData() or "").strip()
            self._rebuild_dynamic_params(alg_id, self._collect_dynamic_params())
        else:
            while self.dynamic_params_layout.rowCount():
                self.dynamic_params_layout.removeRow(0)
            self._dyn_widgets.clear()

    def _collect_dynamic_params(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, (kind, widget) in self._dyn_widgets.items():
            if kind == "choice":
                cb = widget  # type: ignore[assignment]
                data = cb.currentData()
                out[key] = data if data is not None else cb.currentText()
            elif kind == "bool":
                out[key] = widget.isChecked()  # type: ignore[attr-defined]
            elif kind == "int":
                out[key] = int(widget.value())  # type: ignore[attr-defined]
            elif kind == "float":
                out[key] = float(widget.value())  # type: ignore[attr-defined]
        return out

    def _rebuild_dynamic_params(self, alg_id: str, values: dict[str, Any]) -> None:
        while self.dynamic_params_layout.rowCount():
            self.dynamic_params_layout.removeRow(0)
        self._dyn_widgets.clear()
        desc = self._alg_catalog.get(alg_id)
        if desc is None:
            return
        note = " Requires repeated B-scans." if desc.multi_bscan else ""
        self.algorithm_description.setText(f"{desc.label} — {desc.description}{note}")
        for p in desc.parameters:
            if p.key == "bank":
                continue
            cur = values.get(p.key, p.default)
            widget: W.QWidget
            if p.kind == "choice" and p.choices:
                cb = W.QComboBox()
                for ck, clabel in p.choices.items():
                    cb.addItem(f"{clabel} ({ck})", userData=ck)
                match_idx = cb.findData(str(cur))
                if match_idx >= 0:
                    cb.setCurrentIndex(match_idx)
                cb.currentIndexChanged.connect(self._emit_recon_changed)
                widget = cb
            elif p.kind == "bool":
                chk = W.QCheckBox()
                chk.setChecked(bool(cur))
                chk.toggled.connect(self._emit_recon_changed)
                widget = chk
            elif p.kind == "int":
                lo = int(p.min_val) if p.min_val is not None else -10000
                hi = int(p.max_val) if p.max_val is not None else 10000
                st = int(p.step_val) if p.step_val is not None else 1
                sp = make_int_spin(int(cur) if cur is not None else 0, lo, hi, max(1, st))
                sp.valueChanged.connect(self._emit_recon_changed)
                widget = sp
            elif p.kind == "float":
                lo = float(p.min_val) if p.min_val is not None else -1e6
                hi = float(p.max_val) if p.max_val is not None else 1e6
                st = float(p.step_val) if p.step_val is not None else 0.1
                sp = make_double_spin(float(cur) if cur is not None else 0.0, lo, hi, st, 2)
                sp.valueChanged.connect(self._emit_recon_changed)
                widget = sp
            else:
                continue
            if p.tip:
                widget.setToolTip(p.tip)
            self._dyn_widgets[p.key] = (p.kind, widget)
            self.dynamic_params_layout.addRow(f"{p.label}:", widget)

    def _on_scan_mode_changed(self, mode: str) -> None:
        if self._loading:
            return
        if mode == "cscan_3d" and self.n_y.value() <= 1:
            self.n_y.blockSignals(True)
            self.n_y.setValue(16)
            self.n_y.blockSignals(False)
            self._emit_sim_params_changed()
        elif mode == "bscan_doppler" and self.n_y.value() > 1:
            self.n_y.blockSignals(True)
            self.n_y.setValue(1)
            self.n_y.blockSignals(False)
            self._emit_sim_params_changed()

    def _on_ny_changed(self, val: int) -> None:
        if self._loading:
            return
        if val > 1 and self.scan_mode.currentText() == "bscan_doppler":
            self.scan_mode.blockSignals(True)
            self.scan_mode.setCurrentText("cscan_3d")
            self.scan_mode.blockSignals(False)

    def _emit_sim_params_changed(self, *_args) -> None:
        if not self._loading:
            self.sim_params_changed.emit()

    def _wire_sim_dirty_signals(self) -> None:
        spin_widgets = (
            *self.detector_controls.values(), *self.field_gains.values(),
            self.exposure_us, self.exposure_samples, self.sweep_nodes, self.flyback_duty, *self.pivot,
            self.lam0, self.bw, self.n_k, self.rolloff, self.beta2, self.snr_db,
            self.waist, self.z_focus, self.scan_rate, self.oversampling, self.fov_x,
            self.n_alines, self.n_repeats, self.inter_dt, self.n_y,
            self.nz, self.ny, self.nx, self.dz, self.dy, self.dx,
            self.het_level, self.het_corr, self.surf_rough, self.interface_rms, self.ri_std,
            self.blood_mus, self.blood_mua, self.blood_diff, self.blood_rho,
            self.stoch_n, self.stoch_rmean, self.stoch_doppler, self.stoch_kappa, self.stoch_vmean,
            self.tree_r, self.tree_v, self.tree_depth, self.tree_ang, self.tree_tort,
            self.mot_resp_amp, self.mot_resp_hz, self.mot_card_amp, self.mot_card_hz,
            self.mot_z_drift, self.mot_vib, self.mot_sacc_rate, self.mot_sacc_amp, self.mot_jitter,
            self.n_photons, self.max_order, self.n_anchors, self.seed,
        )
        for sp in spin_widgets:
            sp.valueChanged.connect(self._emit_sim_params_changed)

        combo_widgets = (
            self.beam_motion, self.spec_shape, self.domain, self.scan_mode, self.detector_mode,
            self.stoch_loc, self.stoch_rdist, self.stoch_odist, self.stoch_vdist,
            self.ext_kind,
        )
        for cb in combo_widgets:
            cb.currentIndexChanged.connect(self._emit_sim_params_changed)

        check_widgets = (
            self.balanced, self.stoch_en, self.tree_en, self.ext_en,
            self.dynamic_ms, self.mot_en, self.fresnel, self.sep_ss_ms,
        )
        for chk in check_widgets:
            chk.toggled.connect(self._emit_sim_params_changed)

        self.pose_csv.textChanged.connect(self._emit_sim_params_changed)
        self.ext_path.textChanged.connect(self._emit_sim_params_changed)
        self.ext_vel_path.textChanged.connect(self._emit_sim_params_changed)
        self.vessel_table.itemChanged.connect(self._emit_sim_params_changed)

    def _emit_recon_changed(self) -> None:
        if not self._loading:
            self.recon_changed.emit()

    def _browse_pose(self) -> None:
        path, _ = W.QFileDialog.getOpenFileName(self, "Select sample trajectory", "", "Pose tables (*.csv)")
        if path:
            self.pose_csv.setText(path)

    def _browse_external(self) -> None:
        path, _ = W.QFileDialog.getOpenFileName(
            self,
            "Select 3D Vascular Tree or Labeled Volume",
            "",
            "Models (*.swc *.json *.npy *.npz *.h5 *.hdf5 *.tif *.tiff *.nii *.nii.gz);;All (*)",
        )
        if path:
            self.ext_path.setText(path)
            self.ext_en.setChecked(True)
            low = path.lower()
            if low.endswith(".swc"):
                self.ext_kind.setCurrentText("centerline_swc")
            elif low.endswith(".json"):
                self.ext_kind.setCurrentText("manifest" if low.endswith(".phantom.json") else "centerline_json")
            else:
                self.ext_kind.setCurrentText("labeled_volume")

    def _add_vessel_row(self) -> None:
        r = self.vessel_table.rowCount()
        self.vessel_table.insertRow(r)
        for c, val in enumerate(["0", "300", "35", "75", "8"]):
            self.vessel_table.setItem(r, c, W.QTableWidgetItem(val))
        self._emit_sim_params_changed()

    def _del_vessel_row(self) -> None:
        r = self.vessel_table.currentRow()
        if r >= 0:
            self.vessel_table.removeRow(r)
            self._emit_sim_params_changed()

    def load_config(self, cfg: SimulationConfig) -> None:
        self._loading = True
        self._base_config = cfg.model_copy(deep=True)
        try:
            self.lam0.setValue(cfg.source.center_wavelength_nm)
            self.bw.setValue(cfg.source.bandwidth_fwhm_nm)
            self.spec_shape.setCurrentText(cfg.source.spectral_shape)
            self.n_k.setValue(cfg.source.n_k)
            self.domain.setCurrentText(cfg.source.sampling_domain)
            self.rolloff.setValue(cfg.source.rolloff_db_per_mm)
            self.beta2.setValue(cfg.source.dispersion_beta2_fs2)
            self.snr_db.setValue(cfg.source.snr_db)
            self.balanced.setChecked(cfg.source.balanced_detection)
            self.detector_mode.setCurrentText(cfg.source.detector_mode)
            self._on_detector_mode_changed(cfg.source.detector_mode)
            for key, spin in self.detector_controls.items():
                owner = cfg.source if key == "rin_level" else cfg.source.detector
                spin.setValue(getattr(owner, key))
            for key, spin in self.field_gains.items():
                spin.setValue(getattr(cfg.engine, key))
            # Preserve fitted precision when a loaded value is only displayed.
            for spin in (*self.detector_controls.values(), *self.field_gains.values(), self.rolloff):
                spin.setProperty("loadedValue", spin.value())

            self.waist.setValue(cfg.optics.beam_waist_um)
            self.z_focus.setValue(cfg.optics.focal_depth_um)
            self.scan_rate.setValue(cfg.optics.scan_rate_hz * 1e-3)
            self.oversampling.setValue(cfg.optics.oversampling_ratio)
            self.fov_x.setValue(cfg.optics.fov_x_um)
            self.n_alines.setValue(cfg.optics.effective_n_alines)
            self.scan_mode.setCurrentText(cfg.optics.scan_mode)
            self.n_repeats.setValue(cfg.optics.n_bscan_repeats)
            self.inter_dt.setValue(cfg.optics.inter_bscan_dt_s * 1e3)
            self.n_y.setValue(cfg.optics.n_y)

            self.nz.setValue(cfg.tissue.grid_shape[0])
            self.ny.setValue(cfg.tissue.grid_shape[1])
            self.nx.setValue(cfg.tissue.grid_shape[2])
            self.dz.setValue(cfg.tissue.voxel_size_um[0])
            self.dy.setValue(cfg.tissue.voxel_size_um[1])
            self.dx.setValue(cfg.tissue.voxel_size_um[2])
            self.het_level.setValue(cfg.tissue.heterogeneity_level)
            self.het_corr.setValue(cfg.tissue.heterogeneity_corr_um)
            self.surf_rough.setValue(cfg.tissue.surface_roughness_um)
            self.interface_rms.setValue(cfg.tissue.interface_rms_um)
            self.ri_std.setValue(cfg.tissue.ri_fluctuation_std)

            self.blood_mus.setValue(
                6.0 if cfg.flow.blood_mu_s_override_mm_inv is None else cfg.flow.blood_mu_s_override_mm_inv
            )
            self.blood_mua.setValue(cfg.flow.blood_mu_a_mm_inv)
            self.blood_diff.setValue(cfg.flow.diffusion_um2_s)
            self.blood_rho.setValue(cfg.flow.blood_density_um3)

            st = cfg.flow.stochastic
            self.stoch_en.setChecked(st.enabled)
            self.stoch_n.setValue(st.n_vessels)
            self.stoch_loc.setCurrentText(st.location_dist)
            self.stoch_rdist.setCurrentText(st.radius_dist)
            self.stoch_rmean.setValue(st.radius_mean_um)
            self.stoch_odist.setCurrentText(st.orientation_dist)
            self.stoch_doppler.setValue(st.mean_doppler_deg)
            self.stoch_kappa.setValue(st.vmf_kappa)
            self.stoch_vdist.setCurrentText(st.velocity_dist)
            self.stoch_vmean.setValue(st.velocity_mean_mm_s)

            tr = cfg.flow.tree
            self.tree_en.setChecked(tr.enabled)
            self.tree_r.setValue(tr.root_radius_um)
            self.tree_v.setValue(tr.root_velocity_mm_s)
            self.tree_depth.setValue(tr.max_depth)
            self.tree_ang.setValue(tr.branch_angle_deg)
            self.tree_tort.setValue(tr.tortuosity)

            ex = cfg.flow.external
            self.ext_en.setChecked(ex.enabled)
            self.ext_kind.setCurrentText(ex.kind)
            self.ext_path.setText(ex.path)
            self.ext_vel_path.setText(ex.velocity_path)

            self.vessel_table.setRowCount(len(cfg.flow.explicit_vessels))
            for r, v in enumerate(cfg.flow.explicit_vessels):
                for c, val in enumerate([v.center_um[0], v.center_um[2], v.radius_um, v.doppler_angle_deg, v.peak_velocity_mm_s]):
                    self.vessel_table.setItem(r, c, W.QTableWidgetItem(f"{val:.1f}"))

            m = cfg.motion
            self.pose_csv.setText(m.pose_csv)
            for spin, value in zip(self.pivot, m.pivot_um, strict=True):
                spin.setValue(value)
            self.dynamic_ms.setChecked(cfg.engine.dynamic_ms)
            self.exposure_us.setValue(cfg.optics.exposure_s * 1e6)
            self.exposure_samples.setValue(cfg.optics.exposure_samples)
            self.beam_motion.setCurrentText(cfg.optics.beam_motion)
            self.flyback_duty.setValue(cfg.optics.flyback_duty_cycle)
            self.sweep_nodes.setValue(cfg.source.sweep_nodes)
            self.mot_en.setChecked(m.enabled)
            self.mot_resp_amp.setValue(m.axial_resp_amp_um)
            self.mot_resp_hz.setValue(m.axial_resp_hz)
            self.mot_card_amp.setValue(m.axial_cardiac_amp_um)
            self.mot_card_hz.setValue(m.axial_cardiac_hz)
            self.mot_z_drift.setValue(m.axial_drift_um_s)
            self.mot_vib.setValue(m.axial_vib_std_um)
            self.mot_sacc_rate.setValue(m.microsaccade_rate_hz)
            self.mot_sacc_amp.setValue(m.microsaccade_amp_um)
            self.mot_jitter.setValue(m.phase_jitter_std_rad)

            e = cfg.engine
            self.n_photons.setValue(e.n_photons_per_aline)
            self.max_order.setValue(e.max_scattering_order)
            self.n_anchors.setValue(e.n_anchor_wavelengths)
            self.fresnel.setChecked(e.include_fresnel_interfaces)
            self.sep_ss_ms.setChecked(e.separate_ss_ms)
            self.seed.setValue(e.seed)

            rc = cfg.recon
            if self.provider_combo.findText(rc.provider) < 0:
                self.provider_combo.addItem(rc.provider)
            self.provider_combo.setCurrentText(rc.provider)
            self.provider_endpoint.setText(rc.provider_endpoint)
            self.result_cache_mib.setValue(rc.result_cache_mib)
            self._preferred_flow_method = rc.flow_method
            if self.flow_method.isEnabled() and rc.flow_method in self._alg_catalog:
                match_idx = self.flow_method.findData(rc.flow_method)
                if match_idx >= 0:
                    self.flow_method.setCurrentIndex(match_idx)
                dyn_vals = dict(rc.algorithm_params)
                dyn_vals.setdefault("motion", "raw" if rc.motion_corr == "off" else rc.motion_corr)
                self._rebuild_dynamic_params(rc.flow_method, dyn_vals)
            elif not self.flow_method.isEnabled():
                while self.dynamic_params_layout.rowCount():
                    self.dynamic_params_layout.removeRow(0)
                self._dyn_widgets.clear()
        finally:
            self._loading = False
        self._update_readouts()

    def build_config(self) -> SimulationConfig:
        cfg = self._base_config.model_copy(deep=True)
        cfg.source.center_wavelength_nm = self.lam0.value()
        cfg.source.bandwidth_fwhm_nm = self.bw.value()
        cfg.source.spectral_shape = self.spec_shape.currentText()  # type: ignore[assignment]
        cfg.source.n_k = self.n_k.value()
        cfg.source.sampling_domain = self.domain.currentText()  # type: ignore[assignment]
        if self.rolloff.value() != self.rolloff.property("loadedValue"):
            cfg.source.rolloff_db_per_mm = self.rolloff.value()
        cfg.source.detector_mode = self.detector_mode.currentText()
        for key, spin in self.detector_controls.items():
            if spin.value() != spin.property("loadedValue"):
                owner = cfg.source if key == "rin_level" else cfg.source.detector
                setattr(owner, key, spin.value())
        for key, spin in self.field_gains.items():
            if spin.value() != spin.property("loadedValue"):
                setattr(cfg.engine, key, spin.value())
        cfg.source.dispersion_beta2_fs2 = self.beta2.value()
        cfg.source.snr_db = self.snr_db.value()
        cfg.source.balanced_detection = self.balanced.isChecked()

        cfg.optics.beam_waist_um = self.waist.value()
        cfg.optics.focal_depth_um = self.z_focus.value()
        cfg.optics.scan_rate_hz = self.scan_rate.value() * 1e3
        cfg.optics.oversampling_ratio = self.oversampling.value()
        cfg.optics.fov_x_um = self.fov_x.value()
        cfg.optics.n_alines = self.n_alines.value()
        cfg.optics.scan_mode = self.scan_mode.currentText()  # type: ignore[assignment]
        cfg.optics.n_bscan_repeats = self.n_repeats.value()
        cfg.optics.inter_bscan_dt_s = self.inter_dt.value() * 1e-3
        cfg.optics.n_y = self.n_y.value()

        cfg.tissue.grid_shape = (self.nz.value(), self.ny.value(), self.nx.value())
        cfg.tissue.voxel_size_um = (self.dz.value(), self.dy.value(), self.dx.value())
        cfg.tissue.heterogeneity_level = self.het_level.value()
        cfg.tissue.heterogeneity_corr_um = self.het_corr.value()
        cfg.tissue.surface_roughness_um = self.surf_rough.value()
        cfg.tissue.interface_rms_um = self.interface_rms.value()
        cfg.tissue.ri_fluctuation_std = self.ri_std.value()

        cfg.flow.blood_mu_s_override_mm_inv = self.blood_mus.value()
        cfg.flow.blood_mu_a_mm_inv = self.blood_mua.value()
        cfg.flow.diffusion_um2_s = self.blood_diff.value()
        cfg.flow.blood_density_um3 = self.blood_rho.value()

        cfg.flow.stochastic.enabled = self.stoch_en.isChecked()
        cfg.flow.stochastic.n_vessels = self.stoch_n.value()
        cfg.flow.stochastic.location_dist = self.stoch_loc.currentText()  # type: ignore[assignment]
        cfg.flow.stochastic.radius_dist = self.stoch_rdist.currentText()  # type: ignore[assignment]
        cfg.flow.stochastic.radius_mean_um = self.stoch_rmean.value()
        cfg.flow.stochastic.orientation_dist = self.stoch_odist.currentText()  # type: ignore[assignment]
        cfg.flow.stochastic.mean_doppler_deg = self.stoch_doppler.value()
        cfg.flow.stochastic.vmf_kappa = self.stoch_kappa.value()
        cfg.flow.stochastic.velocity_dist = self.stoch_vdist.currentText()  # type: ignore[assignment]
        cfg.flow.stochastic.velocity_mean_mm_s = self.stoch_vmean.value()

        cfg.flow.tree.enabled = self.tree_en.isChecked()
        cfg.flow.tree.root_radius_um = self.tree_r.value()
        cfg.flow.tree.root_velocity_mm_s = self.tree_v.value()
        cfg.flow.tree.max_depth = self.tree_depth.value()
        cfg.flow.tree.branch_angle_deg = self.tree_ang.value()
        cfg.flow.tree.tortuosity = self.tree_tort.value()

        cfg.flow.external.enabled = self.ext_en.isChecked()
        cfg.flow.external.kind = self.ext_kind.currentText()  # type: ignore[assignment]
        cfg.flow.external.path = self.ext_path.text().strip()
        cfg.flow.external.velocity_path = self.ext_vel_path.text().strip()

        cfg.flow.explicit_vessels = self._parse_explicit_vessels()

        cfg.source.sweep_nodes = self.sweep_nodes.value()
        cfg.optics.exposure_s = self.exposure_us.value() / 1e6
        cfg.optics.exposure_samples = self.exposure_samples.value()
        cfg.optics.beam_motion = self.beam_motion.currentText()
        cfg.optics.flyback_duty_cycle = self.flyback_duty.value()
        cfg.motion.pose_csv = self.pose_csv.text().strip()
        if cfg.motion.pose_csv:
            cfg.motion.pose_table = None
        cfg.motion.pivot_um = tuple(spin.value() for spin in self.pivot)
        cfg.engine.dynamic_ms = self.dynamic_ms.isChecked()
        cfg.motion.enabled = self.mot_en.isChecked()
        cfg.motion.axial_resp_amp_um = self.mot_resp_amp.value()
        cfg.motion.axial_resp_hz = self.mot_resp_hz.value()
        cfg.motion.axial_cardiac_amp_um = self.mot_card_amp.value()
        cfg.motion.axial_cardiac_hz = self.mot_card_hz.value()
        cfg.motion.axial_drift_um_s = self.mot_z_drift.value()
        cfg.motion.axial_vib_std_um = self.mot_vib.value()
        cfg.motion.microsaccade_rate_hz = self.mot_sacc_rate.value()
        cfg.motion.microsaccade_amp_um = self.mot_sacc_amp.value()
        cfg.motion.phase_jitter_std_rad = self.mot_jitter.value()

        cfg.engine.n_photons_per_aline = self.n_photons.value()
        cfg.engine.max_scattering_order = self.max_order.value()
        cfg.engine.n_anchor_wavelengths = self.n_anchors.value()
        cfg.engine.include_fresnel_interfaces = self.fresnel.isChecked()
        cfg.engine.separate_ss_ms = self.sep_ss_ms.isChecked()
        cfg.engine.seed = self.seed.value()

        cfg.recon.provider = self.provider_combo.currentText().strip() or "pimlab_grpc"
        cfg.recon.result_cache_mib = self.result_cache_mib.value()
        cfg.recon.provider_endpoint = self.provider_endpoint.text().strip() or "127.0.0.1:50051"
        alg = str(self.flow_method.currentData() or "").strip() if self.flow_method.isEnabled() else ""
        cfg.recon.flow_method = alg or self._preferred_flow_method or "psm"
        cfg.recon.algorithm_params = self._collect_dynamic_params()
        if "motion" in cfg.recon.algorithm_params:
            cfg.recon.motion_corr = str(cfg.recon.algorithm_params["motion"])  # type: ignore[assignment]
        return cfg

    def _parse_explicit_vessels(self) -> list[ExplicitVesselConfig]:
        vessels: list[ExplicitVesselConfig] = []
        for r in range(self.vessel_table.rowCount()):
            try:
                xc = float(self.vessel_table.item(r, 0).text())
                zc = float(self.vessel_table.item(r, 1).text())
                rad = float(self.vessel_table.item(r, 2).text())
                ang = float(self.vessel_table.item(r, 3).text())
                vel = float(self.vessel_table.item(r, 4).text())
                vessels.append(
                    ExplicitVesselConfig(
                        center_um=(xc, 0.0, zc),
                        length_um=320.0,
                        radius_um=max(2.0, rad),
                        wall_thickness_um=max(0.0, rad * 0.16),
                        doppler_angle_deg=ang,
                        azimuth_deg=90.0,
                        peak_velocity_mm_s=vel,
                    )
                )
            except (AttributeError, ValueError):
                continue
        return vessels

    def _update_readouts(self) -> None:
        if self._loading:
            return
        cfg = self.build_config()
        dz_air = cfg.source.axial_resolution_air_um
        zr = cfg.optics.rayleigh_range_um(cfg.source.center_wavelength_um, 1.38)
        dx = cfg.optics.dx_scan_um
        os_eff = cfg.optics.effective_oversampling
        v_max = cfg.optics.max_unambiguous_vz_mm_s(cfg.source.center_wavelength_nm, 1.36)
        self.readout_label.setText(
            f"<b>Derived Optics</b><br>"
            f"Axial res (air): {dz_air:.1f} µm · Spot 2w₀: {2*cfg.optics.beam_waist_um:.1f} µm<br>"
            f"Rayleigh zR: {zr:.0f} µm · Δx: {dx:.2f} µm · OS: {os_eff:.2f}×<br>"
            f"ΔtA: {cfg.optics.dt_aline_s*1e6:.1f} µs · Max |vz| (π): {v_max:.1f} mm/s"
        )
