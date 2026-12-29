"""Built-in physical simulation presets for octsim."""

from __future__ import annotations

from octsim.config.schema import (
    EngineConfig,
    ExplicitVesselConfig,
    FlowConfig,
    MotionArtifactConfig,
    OpticsScanConfig,
    ReconConfig,
    SimulationConfig,
    SourceConfig,
    StochasticVesselsConfig,
    TissueConfig,
    TissueLayerConfig,
    VascularTreeConfig,
)

# These phantoms specify regional bulk indices, without optically resolved
# reflecting surfaces. Preserve volume scattering and optical delay. Reserve
# coherent Fresnel returns for an explicitly modeled interface.


def preset_doppler_tilted_vessels() -> SimulationConfig:
    """Realistic 3D Doppler C-scan with tilted laminar vessels."""
    return SimulationConfig(
        name="doppler_tilted_vessels",
        source=SourceConfig(
            center_wavelength_nm=1310.0,
            bandwidth_fwhm_nm=100.0,
            n_k=512,
            sampling_domain="k_linear",
            rolloff_db_per_mm=6.0,
            snr_db=35.0,
        ),
        optics=OpticsScanConfig(
            beam_waist_um=10.0,
            focal_depth_um=320.0,
            surface_z_um=40.0,
            scan_rate_hz=40_000.0,
            oversampling_ratio=4.0,
            fov_x_um=900.0,
            n_alines=160,
            scan_mode="cscan_3d",
            n_y=16,
        ),
        tissue=TissueConfig(
            grid_shape=(140, 32, 200),
            voxel_size_um=(5.0, 10.0, 5.0),
            heterogeneity_level=0.30,
            heterogeneity_corr_um=25.0,
            surface_roughness_um=4.0,
            ri_fluctuation_std=0.004,
            layers=[
                TissueLayerConfig(
                    name="Epidermis",
                    thickness_um=100.0,
                    n_medium=1.40,
                    mu_a_mm_inv=0.08,
                    particle_diameter_um=0.8,
                    particle_n=1.50,
                    number_density_um3=5.0e-3,
                    mu_s_override_mm_inv=4.5,
                ),
                TissueLayerConfig(
                    name="Dermis",
                    thickness_um=600.0,
                    n_medium=1.38,
                    mu_a_mm_inv=0.04,
                    particle_diameter_um=1.0,
                    particle_n=1.48,
                    number_density_um3=3.5e-3,
                    mu_s_override_mm_inv=3.2,
                ),
            ],
        ),
        flow=FlowConfig(
            blood_particle_diameter_um=6.0,
            blood_particle_n=1.42,
            blood_n_medium=1.36,
            blood_density_um3=4.0e-3,
            blood_mu_a_mm_inv=0.45,
            blood_mu_s_override_mm_inv=6.0,
            blood_g_override=0.92,
            diffusion_um2_s=10.0,
            explicit_vessels=[
                ExplicitVesselConfig(
                    center_um=(-180.0, 0.0, 260.0),
                    length_um=320.0,
                    radius_um=48.0,
                    wall_thickness_um=8.0,
                    doppler_angle_deg=70.0,
                    azimuth_deg=90.0,
                    peak_velocity_mm_s=12.0,
                    profile_power=2.0,
                ),
                ExplicitVesselConfig(
                    center_um=(190.0, 0.0, 320.0),
                    length_um=320.0,
                    radius_um=42.0,
                    wall_thickness_um=7.0,
                    doppler_angle_deg=110.0,
                    azimuth_deg=90.0,
                    peak_velocity_mm_s=10.0,
                    profile_power=2.0,
                ),
                ExplicitVesselConfig(
                    center_um=(10.0, 0.0, 440.0),
                    length_um=320.0,
                    radius_um=32.0,
                    wall_thickness_um=6.0,
                    doppler_angle_deg=90.0,
                    azimuth_deg=90.0,
                    peak_velocity_mm_s=8.0,
                    profile_power=2.0,
                ),
            ],
        ),
        engine=EngineConfig(
            include_fresnel_interfaces=False,
            n_photons_per_aline=128,
            max_scattering_order=4,
            n_anchor_wavelengths=1,
            separate_ss_ms=True,
            seed=42,
        ),
        recon=ReconConfig(
            window="hann",
            zero_pad_factor=2,
            flow_method="pim",
            motion_corr="common",
        ),
    )


def preset_stochastic_microvasculature() -> SimulationConfig:
    """Layered heterogeneous dermis populated with random microvessels."""
    return SimulationConfig(
        name="stochastic_microvasculature",
        source=SourceConfig(
            center_wavelength_nm=1310.0,
            bandwidth_fwhm_nm=110.0,
            n_k=512,
            sampling_domain="lambda_linear",
            rolloff_db_per_mm=8.0,
            snr_db=34.0,
        ),
        optics=OpticsScanConfig(
            beam_waist_um=9.0,
            focal_depth_um=340.0,
            surface_z_um=40.0,
            scan_rate_hz=50_000.0,
            oversampling_ratio=4.5,
            fov_x_um=1000.0,
            n_alines=160,
            scan_mode="cscan_3d",
            n_y=16,
        ),
        tissue=TissueConfig(
            grid_shape=(150, 36, 220),
            voxel_size_um=(5.0, 10.0, 5.0),
            heterogeneity_level=0.45,
            heterogeneity_corr_um=20.0,
            surface_roughness_um=6.0,
            ri_fluctuation_std=0.006,
        ),
        flow=FlowConfig(
            blood_particle_diameter_um=6.0,
            blood_particle_n=1.42,
            blood_n_medium=1.36,
            blood_density_um3=4.0e-3,
            blood_mu_a_mm_inv=0.5,
            blood_mu_s_override_mm_inv=6.0,
            blood_g_override=0.92,
            diffusion_um2_s=12.0,
            stochastic=StochasticVesselsConfig(
                enabled=True,
                n_vessels=10,
                location_dist="layered_depth",
                depth_range_um=(150.0, 560.0),
                depth_mean_um=320.0,
                depth_std_um=100.0,
                radius_dist="lognormal",
                radius_mean_um=28.0,
                radius_std_um=12.0,
                radius_min_um=12.0,
                radius_max_um=55.0,
                orientation_dist="von_mises_fisher",
                mean_doppler_deg=72.0,
                mean_azimuth_deg=85.0,
                vmf_kappa=5.0,
                velocity_dist="murray_coupled",
                velocity_mean_mm_s=9.0,
                velocity_std_mm_s=3.5,
                wall_ratio=0.16,
            ),
        ),
        engine=EngineConfig(
            include_fresnel_interfaces=False,
            n_photons_per_aline=128,
            max_scattering_order=4,
            seed=123,
        ),
        recon=ReconConfig(flow_method="dls_pim", motion_corr="guard"),
    )


def preset_vascular_tree_3d_cscan() -> SimulationConfig:
    """3D Murray's-law vascular centerline tree in turbid tissue with C-scan + motion."""
    return SimulationConfig(
        name="vascular_tree_3d_cscan",
        source=SourceConfig(
            center_wavelength_nm=1310.0,
            bandwidth_fwhm_nm=100.0,
            n_k=512,
            sampling_domain="k_linear",
            snr_db=35.0,
        ),
        optics=OpticsScanConfig(
            beam_waist_um=12.0,
            focal_depth_um=320.0,
            surface_z_um=40.0,
            scan_rate_hz=40_000.0,
            oversampling_ratio=3.0,
            fov_x_um=850.0,
            n_alines=96,
            scan_mode="cscan_3d",
            n_bscan_repeats=1,
            n_y=16,
            flyback_duty_cycle=0.8,
        ),
        tissue=TissueConfig(
            grid_shape=(128, 64, 180),
            voxel_size_um=(5.0, 10.0, 5.0),
            heterogeneity_level=0.35,
            heterogeneity_corr_um=30.0,
            surface_roughness_um=4.0,
        ),
        flow=FlowConfig(
            blood_particle_diameter_um=6.0,
            blood_density_um3=4.0e-3,
            blood_mu_a_mm_inv=0.45,
            blood_mu_s_override_mm_inv=6.0,
            blood_g_override=0.92,
            diffusion_um2_s=10.0,
            tree=VascularTreeConfig(
                enabled=True,
                root_pos_um=(-340.0, 0.0, 240.0),
                root_dir=(0.94, 0.08, 0.22),
                root_radius_um=48.0,
                root_velocity_mm_s=10.0,
                max_depth=3,
                branch_length_um=200.0,
                branch_angle_deg=28.0,
                tortuosity=0.12,
                murray_exponent=3.0,
            ),
        ),
        motion=MotionArtifactConfig(
            enabled=True,
            axial_resp_amp_um=1.5,
            axial_resp_hz=0.3,
            axial_cardiac_amp_um=0.6,
            axial_cardiac_hz=1.2,
            microsaccade_rate_hz=3.0,
            microsaccade_amp_um=12.0,
            phase_jitter_std_rad=0.04,
        ),
        engine=EngineConfig(
            include_fresnel_interfaces=False,
            n_photons_per_aline=200,
            max_scattering_order=4,
            seed=7,
        ),
        recon=ReconConfig(flow_method="pim", motion_corr="common"),
    )


def preset_bm_scan_octa() -> SimulationConfig:
    """Repeated B-scan OCTA mode (comparable to original OCTA_MC)."""
    return SimulationConfig(
        name="bm_scan_octa",
        source=SourceConfig(
            center_wavelength_nm=1300.0,
            bandwidth_fwhm_nm=100.0,
            n_k=512,
            sampling_domain="k_linear",
            snr_db=34.0,
        ),
        optics=OpticsScanConfig(
            beam_waist_um=10.0,
            focal_depth_um=320.0,
            surface_z_um=40.0,
            scan_rate_hz=50_000.0,
            oversampling_ratio=2.5,
            fov_x_um=800.0,
            n_alines=128,
            scan_mode="bm_scan_octa",
            n_bscan_repeats=4,
            inter_bscan_dt_s=0.008,
        ),
        tissue=TissueConfig(
            grid_shape=(130, 32, 180),
            voxel_size_um=(5.0, 10.0, 5.0),
            heterogeneity_level=0.20,
            surface_roughness_um=3.0,
        ),
        flow=FlowConfig(
            blood_particle_diameter_um=6.0,
            blood_particle_n=1.42,
            blood_n_medium=1.36,
            blood_density_um3=4.0e-3,
            blood_mu_a_mm_inv=0.35,
            blood_mu_s_override_mm_inv=6.0,
            blood_g_override=0.92,
            diffusion_um2_s=10.0,
            explicit_vessels=[
                ExplicitVesselConfig(
                    center_um=(-160.0, 0.0, 260.0),
                    length_um=300.0,
                    radius_um=50.0,
                    wall_thickness_um=10.0,
                    doppler_angle_deg=90.0,
                    azimuth_deg=90.0,
                    peak_velocity_mm_s=3.0,
                ),
                ExplicitVesselConfig(
                    center_um=(180.0, 0.0, 340.0),
                    length_um=300.0,
                    radius_um=38.0,
                    wall_thickness_um=8.0,
                    doppler_angle_deg=75.0,
                    azimuth_deg=90.0,
                    peak_velocity_mm_s=5.0,
                ),
            ],
        ),
        engine=EngineConfig(
            include_fresnel_interfaces=False,
            n_photons_per_aline=300,
            max_scattering_order=6,
            separate_ss_ms=True,
            seed=101,
        ),
        recon=ReconConfig(flow_method="bm_amp_decorr", motion_corr="common"),
    )


def preset_retinal_840nm() -> SimulationConfig:
    """High-resolution 840 nm layered retinal phantom with capillary plexuses."""
    return SimulationConfig(
        name="retinal_840nm",
        source=SourceConfig(
            center_wavelength_nm=840.0,
            bandwidth_fwhm_nm=65.0,
            n_k=512,
            sampling_domain="lambda_linear",
            rolloff_db_per_mm=10.0,
            dispersion_beta2_fs2=300.0,
            snr_db=36.0,
        ),
        optics=OpticsScanConfig(
            beam_waist_um=7.5,
            focal_depth_um=240.0,
            surface_z_um=40.0,
            scan_rate_hz=70_000.0,
            oversampling_ratio=4.0,
            fov_x_um=800.0,
            n_alines=160,
            scan_mode="cscan_3d",
            n_y=16,
        ),
        tissue=TissueConfig(
            grid_shape=(130, 32, 180),
            voxel_size_um=(4.0, 8.0, 5.0),
            n_background=1.336,
            heterogeneity_level=0.28,
            heterogeneity_corr_um=18.0,
            surface_roughness_um=3.0,
            layers=[
                TissueLayerConfig(
                    name="NFL",
                    thickness_um=60.0,
                    n_medium=1.38,
                    mu_a_mm_inv=0.05,
                    particle_diameter_um=0.7,
                    particle_n=1.46,
                    number_density_um3=6.0e-3,
                    mu_s_override_mm_inv=4.0,
                ),
                TissueLayerConfig(
                    name="IPL/INL",
                    thickness_um=160.0,
                    n_medium=1.36,
                    mu_a_mm_inv=0.04,
                    particle_diameter_um=0.9,
                    particle_n=1.45,
                    number_density_um3=3.5e-3,
                    mu_s_override_mm_inv=2.5,
                ),
                TissueLayerConfig(
                    name="RPE",
                    thickness_um=35.0,
                    n_medium=1.44,
                    mu_a_mm_inv=1.2,
                    particle_diameter_um=0.6,
                    particle_n=1.60,
                    number_density_um3=8.0e-3,
                    mu_s_override_mm_inv=10.0,
                ),
                TissueLayerConfig(
                    name="Choroid",
                    thickness_um=260.0,
                    n_medium=1.39,
                    mu_a_mm_inv=0.25,
                    particle_diameter_um=1.0,
                    particle_n=1.50,
                    number_density_um3=4.0e-3,
                    mu_s_override_mm_inv=3.5,
                ),
            ],
        ),
        flow=FlowConfig(
            blood_particle_diameter_um=6.0,
            blood_particle_n=1.41,
            blood_n_medium=1.35,
            blood_density_um3=4.0e-3,
            blood_mu_a_mm_inv=0.6,
            blood_mu_s_override_mm_inv=6.5,
            blood_g_override=0.92,
            diffusion_um2_s=10.0,
            explicit_vessels=[
                ExplicitVesselConfig(
                    center_um=(-120.0, 0.0, 125.0),
                    length_um=280.0,
                    radius_um=26.0,
                    wall_thickness_um=4.0,
                    doppler_angle_deg=72.0,
                    azimuth_deg=90.0,
                    peak_velocity_mm_s=10.0,
                ),
                ExplicitVesselConfig(
                    center_um=(150.0, 0.0, 340.0),
                    length_um=280.0,
                    radius_um=34.0,
                    wall_thickness_um=5.0,
                    doppler_angle_deg=108.0,
                    azimuth_deg=90.0,
                    peak_velocity_mm_s=9.0,
                ),
            ],
        ),
        engine=EngineConfig(
            include_fresnel_interfaces=False,
            n_photons_per_aline=128,
            max_scattering_order=4,
            seed=840,
        ),
        recon=ReconConfig(flow_method="pim", motion_corr="common"),
    )


PRESETS = {
    "doppler_tilted_vessels": preset_doppler_tilted_vessels,
    "stochastic_microvasculature": preset_stochastic_microvasculature,
    "vascular_tree_3d_cscan": preset_vascular_tree_3d_cscan,
    "bm_scan_octa": preset_bm_scan_octa,
    "retinal_840nm": preset_retinal_840nm,
}


def get_preset(name: str) -> SimulationConfig:
    if name not in PRESETS:
        raise KeyError(f"Unknown preset '{name}'. Available: {list(PRESETS)}")
    return PRESETS[name]()


def list_presets() -> list[str]:
    return list(PRESETS.keys())
