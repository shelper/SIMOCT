"""Tabbed simulation parameter editor synchronized with SimulationConfig."""

from __future__ import annotations

from PySide6 import QtWidgets as W
from PySide6.QtCore import Signal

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


class ParamsPanel(W.QWidget):
    """Grouped tabbed parameter dock with live derived optics readouts."""

    recon_changed = Signal()
    phantom_dirty = Signal()

    def __init__(self, config: SimulationConfig, parent: W.QWidget | None = None) -> None:
        super().__init__(parent)
        self._loading = False
        self._base_config = config.model_copy(deep=True)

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

        self.load_config(config)

    # --- Tab 1: Source & Optics ---
    def _build_source_optics_tab(self) -> None:
        w = W.QWidget()
        lay = W.QVBoxLayout(w)

        s_box, s_form = make_section("Light Source & Interferometer")
        self.lam0 = make_double_spin(1310, 400, 3000, 10, 1, " nm")
        self.bw = make_double_spin(100, 5, 500, 5, 1, " nm")
        self.spec_shape = make_combo(["gaussian", "super_gaussian", "lorentzian"])
        self.n_k = make_int_spin(512, 64, 4096, 64)
        self.domain = make_combo(["k_linear", "lambda_linear"])
        self.rolloff = make_double_spin(6.0, 0.0, 60.0, 1.0, 1, " dB/mm")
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
        s_form.addRow("Target SNR:", self.snr_db)
        s_form.addRow(self.balanced)
        lay.addWidget(s_box)

        o_box, o_form = make_section("Beam Optics & Scanning")
        self.waist = make_double_spin(10.0, 1.0, 100.0, 0.5, 1, " µm")
        self.z_focus = make_double_spin(320.0, 0.0, 2000.0, 10.0, 0, " µm")
        self.scan_rate = make_double_spin(40.0, 1.0, 500.0, 5.0, 1, " kHz")
        self.oversampling = make_double_spin(4.0, 0.5, 40.0, 0.5, 1, "×")
        self.fov_x = make_double_spin(900.0, 50.0, 5000.0, 50.0, 0, " µm")
        self.n_alines = make_int_spin(256, 8, 8192, 32)
        self.scan_mode = make_combo(["bscan_doppler", "bm_scan_octa", "cscan_3d"])
        self.n_repeats = make_int_spin(1, 1, 32, 1)
        self.inter_dt = make_double_spin(5.0, 0.2, 100.0, 0.5, 1, " ms")
        self.n_y = make_int_spin(1, 1, 512, 4)
        self.fov_y = make_double_spin(500.0, 20.0, 5000.0, 20.0, 0, " µm")
        o_form.addRow("Beam waist w₀:", self.waist)
        o_form.addRow("Focal depth:", self.z_focus)
        o_form.addRow("Scan rate fA:", self.scan_rate)
        o_form.addRow("Oversampling:", self.oversampling)
        o_form.addRow("FOV x:", self.fov_x)
        o_form.addRow("A-lines Nx:", self.n_alines)
        o_form.addRow("Scan mode:", self.scan_mode)
        o_form.addRow("B-scan repeats:", self.n_repeats)
        o_form.addRow("Inter-B-scan ΔT:", self.inter_dt)
        o_form.addRow("C-scan frames Ny:", self.n_y)
        o_form.addRow("FOV y:", self.fov_y)
        lay.addWidget(o_box)
        lay.addStretch(1)

        for sb in (self.lam0, self.bw, self.waist, self.z_focus, self.scan_rate, self.fov_x, self.oversampling):
            sb.valueChanged.connect(self._update_readouts)
        self.n_alines.valueChanged.connect(self._update_readouts)

        self.tabs.addTab(make_scrollable(w), "Source")

    # --- Tab 2: Tissue & Heterogeneity ---
    def _build_tissue_tab(self) -> None:
        w = W.QWidget()
        lay = W.QVBoxLayout(w)
        t_box, t_form = make_section("3D Turbid Tissue Grid")
        self.nz = make_int_spin(140, 32, 512, 8)
        self.ny = make_int_spin(32, 4, 256, 4)
        self.nx = make_int_spin(200, 32, 512, 8)
        self.dz = make_double_spin(5.0, 1.0, 50.0, 0.5, 1, " µm")
        self.dy = make_double_spin(10.0, 1.0, 50.0, 0.5, 1, " µm")
        self.dx = make_double_spin(5.0, 1.0, 50.0, 0.5, 1, " µm")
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
        self.ri_std = make_double_spin(0.004, 0.0, 0.05, 0.001, 4)
        h_form.addRow("Heterogeneity η:", self.het_level)
        h_form.addRow("Corr. length:", self.het_corr)
        h_form.addRow("Surface rough.:", self.surf_rough)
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
        self.ext_kind = make_combo(["centerline_swc", "centerline_json", "labeled_volume"])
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
        self.fresnel = W.QCheckBox("Include Fresnel interfaces")
        self.sep_ss_ms = W.QCheckBox("Separate SS / MS signals")
        self.seed = make_int_spin(42, 0, 999999, 1)
        e_form.addRow("Photons / A-line:", self.n_photons)
        e_form.addRow("Max scat. order:", self.max_order)
        e_form.addRow("Spectral anchors:", self.n_anchors)
        e_form.addRow(self.fresnel)
        e_form.addRow(self.sep_ss_ms)
        e_form.addRow("Random seed:", self.seed)
        lay.addWidget(e_box)

        r_box, r_form = make_section("Flow Preview (Live — No Re-Sim)")
        self.flow_method = make_combo(["pim", "dls_pim", "psm", "octa"])
        self.motion_corr = make_combo(["off", "common", "guard"])
        self.pim_alpha = make_double_spin(1.0, 0.1, 4.0, 0.1, 2)
        self.pim_sz = make_double_spin(2.0, 0.0, 16.0, 0.5, 1)
        self.pim_sx = make_double_spin(8.0, 0.0, 64.0, 1.0, 1)
        self.pim_lag = make_int_spin(1, 1, 8, 1)
        self.octa_kernel = make_int_spin(5, 3, 15, 2)
        r_form.addRow("Estimator:", self.flow_method)
        r_form.addRow("Motion corr:", self.motion_corr)
        r_form.addRow("PIM α:", self.pim_alpha)
        r_form.addRow("Smooth σz:", self.pim_sz)
        r_form.addRow("Smooth σx:", self.pim_sx)
        r_form.addRow("Lag L:", self.pim_lag)
        r_form.addRow("OCTA kernel:", self.octa_kernel)
        lay.addWidget(r_box)
        lay.addStretch(1)

        for sig_src in (self.flow_method, self.motion_corr):
            sig_src.currentIndexChanged.connect(self._emit_recon_changed)
        for sp in (self.pim_alpha, self.pim_sz, self.pim_sx, self.pim_lag, self.octa_kernel):
            sp.valueChanged.connect(self._emit_recon_changed)

        self.tabs.addTab(make_scrollable(w), "Engine")

    def _emit_recon_changed(self) -> None:
        if not self._loading:
            self.recon_changed.emit()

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
                self.ext_kind.setCurrentText("centerline_json")
            else:
                self.ext_kind.setCurrentText("labeled_volume")

    def _add_vessel_row(self) -> None:
        r = self.vessel_table.rowCount()
        self.vessel_table.insertRow(r)
        for c, val in enumerate(["0", "300", "35", "75", "8"]):
            self.vessel_table.setItem(r, c, W.QTableWidgetItem(val))

    def _del_vessel_row(self) -> None:
        r = self.vessel_table.currentRow()
        if r >= 0:
            self.vessel_table.removeRow(r)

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
            self.fov_y.setValue(cfg.optics.fov_y_um)

            self.nz.setValue(cfg.tissue.grid_shape[0])
            self.ny.setValue(cfg.tissue.grid_shape[1])
            self.nx.setValue(cfg.tissue.grid_shape[2])
            self.dz.setValue(cfg.tissue.voxel_size_um[0])
            self.dy.setValue(cfg.tissue.voxel_size_um[1])
            self.dx.setValue(cfg.tissue.voxel_size_um[2])
            self.het_level.setValue(cfg.tissue.heterogeneity_level)
            self.het_corr.setValue(cfg.tissue.heterogeneity_corr_um)
            self.surf_rough.setValue(cfg.tissue.surface_roughness_um)
            self.ri_std.setValue(cfg.tissue.ri_fluctuation_std)

            self.blood_mus.setValue(cfg.flow.blood_mu_s_override_mm_inv or 6.0)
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
            self.flow_method.setCurrentText(rc.flow_method)
            self.motion_corr.setCurrentText(rc.motion_corr)
            self.pim_alpha.setValue(rc.pim_alpha)
            self.pim_sz.setValue(rc.pim_sigma_z)
            self.pim_sx.setValue(rc.pim_sigma_x)
            self.pim_lag.setValue(rc.pim_lag)
            self.octa_kernel.setValue(rc.octa_kernel)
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
        cfg.source.rolloff_db_per_mm = self.rolloff.value()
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
        cfg.optics.fov_y_um = self.fov_y.value()

        cfg.tissue.grid_shape = (self.nz.value(), self.ny.value(), self.nx.value())
        cfg.tissue.voxel_size_um = (self.dz.value(), self.dy.value(), self.dx.value())
        cfg.tissue.heterogeneity_level = self.het_level.value()
        cfg.tissue.heterogeneity_corr_um = self.het_corr.value()
        cfg.tissue.surface_roughness_um = self.surf_rough.value()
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
        cfg.flow.explicit_vessels = vessels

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

        cfg.recon.flow_method = self.flow_method.currentText()  # type: ignore[assignment]
        cfg.recon.motion_corr = self.motion_corr.currentText()  # type: ignore[assignment]
        cfg.recon.pim_alpha = self.pim_alpha.value()
        cfg.recon.pim_sigma_z = self.pim_sz.value()
        cfg.recon.pim_sigma_x = self.pim_sx.value()
        cfg.recon.pim_lag = self.pim_lag.value()
        cfg.recon.octa_kernel = self.octa_kernel.value()
        return cfg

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
