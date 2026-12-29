"""Unit-consistent Pydantic v2 configuration schema for octsim.

User-facing config units are explicit in field names:
  - nm: wavelengths
  - um: spatial dimensions, depths, waists, voxel sizes
  - um2_s: diffusion coefficients
  - mm_s: flow velocities
  - mm_inv: absorption/scattering coefficients (1/mm)
  - hz: rates / frequencies
  - deg: angles
  - fs2 / fs3: dispersion coefficients
  - db: decibels

Internal physics kernels convert strictly to: um, s, rad, rad/um, um/s, 1/um.
"""

from __future__ import annotations

import math
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

SpectralShape = Literal["gaussian", "super_gaussian", "lorentzian"]
SamplingDomain = Literal["k_linear", "lambda_linear"]
ScanMode = Literal["bscan_doppler", "bm_scan_octa", "cscan_3d"]
LocationDist = Literal["uniform", "poisson_disk", "layered_depth"]
RadiusDist = Literal["fixed", "uniform", "lognormal", "gamma"]
OrientationDist = Literal["fixed", "uniform_range", "von_mises_fisher", "isotropic_3d"]
VelocityDist = Literal["fixed", "uniform", "lognormal", "murray_coupled"]
ExternalModelKind = Literal["centerline_swc", "centerline_json", "labeled_volume", "manifest"]
WindowType = Literal["hann", "hamming", "blackman", "boxcar"]
FlowMethod = str
MotionCorrMode = Literal["raw", "off", "common", "guard"]


class DetectorConfig(BaseModel):
    """Physical mode. Powers are mean per spectral bin before an ideal 50:50 splitter."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_assignment=True)

    sample_power: float = Field(1.0, ge=0.0)
    reference_power: float = Field(1.0, ge=0.0)
    gain: float = Field(1.0, gt=0.0)  # output units / power
    offset: float = 0.0
    read_noise_std: float = Field(0.0, ge=0.0)  # output units after subtraction
    shot_variance_per_power: float = Field(0.0, ge=0.0)  # output units squared / power


class SourceConfig(BaseModel):
    """Broadband OCT light source and interferometer configuration."""

    center_wavelength_nm: float = Field(1310.0, gt=200.0, lt=5000.0)
    bandwidth_fwhm_nm: float = Field(100.0, gt=1.0, lt=1000.0)
    spectral_shape: SpectralShape = "gaussian"
    super_gaussian_order: float = Field(2.0, gt=0.5, le=10.0)
    n_k: int = Field(1024, ge=64, le=16384)
    sampling_domain: SamplingDomain = "k_linear"
    measured_k_rad_um: list[float] | None = None
    sample_offsets_s: list[float] | None = None  # time from line start, in acquisition order
    sweep_nodes: int = Field(8, ge=2, le=16384)
    rolloff_db_per_mm: float = Field(6.0, ge=0.0, le=100.0)
    dispersion_beta2_fs2: float = 0.0
    dispersion_beta3_fs3: float = 0.0
    detector_mode: Literal["relative", "physical"] = "relative"
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    ref_power_ratio: float = Field(10.0, gt=0.0)
    balanced_detection: bool = True
    snr_db: float = Field(35.0, ge=0.0, le=120.0)
    rin_level: float = Field(0.0, ge=0.0, le=1.0)
    # Spectral range span multiplier relative to FWHM (default 3.0 covers >99.9% of Gaussian power)
    bandwidth_span_factor: float = Field(3.0, ge=1.5, le=6.0)

    @model_validator(mode="after")
    def _check_bandwidth(self) -> SourceConfig:
        if self.bandwidth_fwhm_nm * self.bandwidth_span_factor * 0.5 >= self.center_wavelength_nm:
            raise ValueError("Spectral span exceeds center wavelength (negative wavelength).")
        return self

    @property
    def center_wavelength_um(self) -> float:
        return self.center_wavelength_nm * 1e-3

    @property
    def bandwidth_fwhm_um(self) -> float:
        return self.bandwidth_fwhm_nm * 1e-3

    def measured_k(self) -> list[float] | None:
        if self.measured_k_rad_um is None:
            return None
        axis = self.measured_k_rad_um
        if len(axis) != self.n_k or not all(math.isfinite(k) and k > 0 for k in axis):
            raise ValueError("measured_k_rad_um must contain n_k positive, finite samples")
        if not (all(a < b for a, b in pairwise(axis)) or all(a > b for a, b in pairwise(axis))):
            raise ValueError("Measured wavenumbers must be strictly monotone in acquisition order")
        return axis

    @property
    def lambda_min_um(self) -> float:
        if (axis := self.measured_k()) is not None:
            return 2 * math.pi / max(axis)
        half_span = 0.5 * self.bandwidth_fwhm_um * self.bandwidth_span_factor
        return max(0.2, self.center_wavelength_um - half_span)

    @property
    def lambda_max_um(self) -> float:
        if (axis := self.measured_k()) is not None:
            return 2 * math.pi / min(axis)
        half_span = 0.5 * self.bandwidth_fwhm_um * self.bandwidth_span_factor
        return self.center_wavelength_um + half_span

    @property
    def k0_rad_um(self) -> float:
        return 2.0 * math.pi / self.center_wavelength_um

    @property
    def k_min_rad_um(self) -> float:
        return 2.0 * math.pi / self.lambda_max_um

    @property
    def k_max_rad_um(self) -> float:
        return 2.0 * math.pi / self.lambda_min_um

    @property
    def dk_rad_um(self) -> float:
        return (self.k_max_rad_um - self.k_min_rad_um) / max(self.n_k - 1, 1)

    @property
    def axial_resolution_air_um(self) -> float:
        """Theoretical FWHM axial coherence length in air (Gaussian spectrum)."""
        return (2.0 * math.log(2.0) / math.pi) * (
            self.center_wavelength_um**2 / self.bandwidth_fwhm_um
        )

    @property
    def max_depth_air_um(self) -> float:
        """Nyquist one-sided imaging depth in air (half of unambiguous OPL range)."""
        return math.pi / (2.0 * self.dk_rad_um)


class OpticsScanConfig(BaseModel):
    """Focused Gaussian beam optics and scanning protocol."""

    model_config = ConfigDict(extra="ignore")

    beam_waist_um: float = Field(10.0, gt=0.5, le=200.0)
    focal_length_mm: float | None = Field(None, gt=0.5)
    beam_diameter_mm: float | None = Field(None, gt=0.05)
    focal_depth_um: float = Field(350.0, ge=0.0)
    surface_z_um: float = Field(50.0, ge=0.0)
    scan_rate_hz: float = Field(50_000.0, gt=10.0)
    exposure_s: float = Field(0.0, ge=0.0)
    exposure_samples: int = Field(5, ge=1, le=128)
    beam_motion: Literal["stepped", "continuous"] = "stepped"
    oversampling_ratio: float = Field(4.0, gt=0.1, le=100.0)
    fov_x_um: float = Field(1000.0, gt=1.0)
    n_alines: int | None = Field(None, ge=1, le=16384)
    scan_mode: ScanMode = "bscan_doppler"
    n_bscan_repeats: int = Field(1, ge=1, le=64)
    inter_bscan_dt_s: float = Field(0.005, gt=0.0)
    n_y: int = Field(1, ge=1, le=2048)
    flyback_duty_cycle: float = Field(0.8, gt=0.05, le=1.0)

    def effective_beam_waist_um(self, lambda0_um: float, n_medium: float = 1.38) -> float:
        if self.focal_length_mm is not None and self.beam_diameter_mm is not None:
            # 1/e^2 waist radius w0 = (2 * lambda * f) / (pi * D * n)
            na_eff = min(0.95, (self.beam_diameter_mm * 0.5) / self.focal_length_mm)
            return (lambda0_um / n_medium) / (math.pi * na_eff)
        return self.beam_waist_um

    def rayleigh_range_um(self, lambda_um: float, n_medium: float = 1.38) -> float:
        w0 = self.effective_beam_waist_um(lambda_um, n_medium)
        return math.pi * w0 * w0 * n_medium / lambda_um

    @property
    def effective_n_alines(self) -> int:
        if self.n_alines is not None:
            return self.n_alines
        dx = (2.0 * self.beam_waist_um) / self.oversampling_ratio
        return max(2, int(round(self.fov_x_um / dx)))

    @property
    def dx_scan_um(self) -> float:
        n = self.effective_n_alines
        if n <= 1:
            return 0.0
        return self.fov_x_um / (n - 1)

    @property
    def effective_oversampling(self) -> float:
        dx = self.dx_scan_um
        if dx <= 0.0:
            return float("inf")
        return (2.0 * self.beam_waist_um) / dx

    @property
    def dt_aline_s(self) -> float:
        return 1.0 / self.scan_rate_hz

    def max_unambiguous_vz_mm_s(self, lambda0_nm: float, n_medium: float = 1.38) -> float:
        """Maximum axial velocity before |phase shift| = pi between adjacent A-lines."""
        lam_um = lambda0_nm * 1e-3
        v_um_s = lam_um / (4.0 * n_medium * self.dt_aline_s)
        return v_um_s * 1e-3

    @property
    def total_bscans(self) -> int:
        if self.scan_mode == "bscan_doppler":
            return self.n_y
        if self.scan_mode == "bm_scan_octa":
            return self.n_y * max(2, self.n_bscan_repeats)
        return self.n_y * self.n_bscan_repeats


class TissueLayerConfig(BaseModel):
    """Optical and scatterer properties for one horizontal tissue layer."""

    name: str = "Tissue"
    thickness_um: float = Field(250.0, gt=0.0)
    n_medium: float = Field(1.38, ge=1.0, le=2.5)
    mu_a_mm_inv: float = Field(0.05, ge=0.0)
    particle_diameter_um: float = Field(2.0, gt=0.05, le=30.0)
    particle_n: float = Field(1.52, ge=1.0, le=3.0)
    number_density_um3: float = Field(2e-4, ge=0.0)
    mu_s_override_mm_inv: float | None = Field(None, ge=0.0)
    g_override: float | None = Field(None, ge=-0.99, le=0.99)


def _default_layers() -> list[TissueLayerConfig]:
    return [
        TissueLayerConfig(
            name="Epidermis",
            thickness_um=110.0,
            n_medium=1.40,
            mu_a_mm_inv=0.08,
            particle_diameter_um=0.8,
            particle_n=1.50,
            number_density_um3=5.0e-3,
            mu_s_override_mm_inv=4.5,
        ),
        TissueLayerConfig(
            name="Dermis",
            thickness_um=690.0,
            n_medium=1.38,
            mu_a_mm_inv=0.04,
            particle_diameter_um=1.0,
            particle_n=1.48,
            number_density_um3=3.5e-3,
            mu_s_override_mm_inv=3.2,
        ),
    ]


class TissueConfig(BaseModel):
    """3D voxelized turbid tissue volume with correlated heterogeneity."""

    grid_shape: tuple[int, int, int] = (160, 48, 220)  # (Nz, Ny, Nx)
    voxel_size_um: tuple[float, float, float] = (5.0, 10.0, 5.0)  # (dz, dy, dx)
    n_background: float = Field(1.33, ge=1.0, le=2.0)
    layers: list[TissueLayerConfig] = Field(default_factory=_default_layers)
    heterogeneity_level: float = Field(0.25, ge=0.0, le=1.0)
    heterogeneity_corr_um: float = Field(25.0, ge=2.0, le=500.0)
    surface_roughness_um: float = Field(4.0, ge=0.0, le=100.0)
    # Unresolved Gaussian height variation within an optical spot, distinct
    # from the spatially resolved layer undulations above. Zero is smooth.
    interface_rms_um: float = Field(0.0, ge=0.0, allow_inf_nan=False)
    ri_fluctuation_std: float = Field(0.004, ge=0.0, le=0.1)


class ExplicitVesselConfig(BaseModel):
    """Manually specified cylindrical vessel with arbitrary 3D orientation."""

    center_um: tuple[float, float, float] = (0.0, 0.0, 300.0)
    length_um: float = Field(500.0, gt=10.0)
    radius_um: float = Field(45.0, gt=2.0)
    wall_thickness_um: float = Field(8.0, ge=0.0)
    # Polar angle relative to beam (+z) axis: 90 deg = pure transverse, <90 = flowing downward (+vz)
    doppler_angle_deg: float = Field(75.0, ge=0.0, le=180.0)
    azimuth_deg: float = Field(0.0, ge=-180.0, le=180.0)
    peak_velocity_mm_s: float = Field(4.0, ge=-500.0, le=500.0)
    profile_power: float = Field(2.0, ge=0.5, le=20.0)
    pulsatility_amp: float = Field(0.0, ge=0.0, le=1.0)
    heart_rate_hz: float = Field(1.2, gt=0.0, le=20.0)


class StochasticVesselsConfig(BaseModel):
    """Stochastic vessel population with configurable location, size, orientation, and flow."""

    enabled: bool = False
    n_vessels: int = Field(8, ge=1, le=200)
    location_dist: LocationDist = "layered_depth"
    depth_range_um: tuple[float, float] = (140.0, 580.0)
    depth_mean_um: float = 320.0
    depth_std_um: float = 90.0
    radius_dist: RadiusDist = "lognormal"
    radius_mean_um: float = Field(28.0, gt=2.0)
    radius_std_um: float = Field(10.0, ge=0.0)
    radius_min_um: float = Field(10.0, gt=1.0)
    radius_max_um: float = Field(75.0, gt=2.0)
    orientation_dist: OrientationDist = "von_mises_fisher"
    doppler_angle_range_deg: tuple[float, float] = (60.0, 88.0)
    mean_doppler_deg: float = Field(75.0, ge=0.0, le=180.0)
    mean_azimuth_deg: float = Field(45.0, ge=-180.0, le=180.0)
    vmf_kappa: float = Field(4.0, ge=0.0, le=200.0)
    velocity_dist: VelocityDist = "murray_coupled"
    velocity_mean_mm_s: float = Field(3.5, gt=0.0)
    velocity_std_mm_s: float = Field(1.5, ge=0.0)
    wall_ratio: float = Field(0.15, ge=0.0, le=1.0)
    profile_power: float = Field(2.0, ge=0.5, le=20.0)


class VascularTreeConfig(BaseModel):
    """Procedural 3D Murray's-law branching vascular centerline tree."""

    enabled: bool = False
    root_pos_um: tuple[float, float, float] = (-350.0, 0.0, 220.0)
    root_dir: tuple[float, float, float] = (0.95, 0.15, 0.25)
    root_radius_um: float = Field(45.0, gt=3.0)
    root_velocity_mm_s: float = Field(6.0, gt=0.0)
    max_depth: int = Field(3, ge=1, le=6)
    branch_length_um: float = Field(180.0, gt=20.0)
    branch_angle_deg: float = Field(30.0, gt=5.0, lt=85.0)
    tortuosity: float = Field(0.15, ge=0.0, le=0.8)
    murray_exponent: float = Field(3.0, ge=1.5, le=4.5)
    wall_ratio: float = Field(0.15, ge=0.0, le=1.0)
    profile_power: float = Field(2.0, ge=0.5, le=20.0)


class ExternalModelConfig(BaseModel):
    """External vascular centerline tree (.swc/.json) or labeled 3D volume."""

    enabled: bool = False
    kind: ExternalModelKind = "centerline_swc"
    path: str = ""
    velocity_path: str = ""
    scale_um: float = Field(1.0, gt=0.0)
    default_peak_velocity_mm_s: float = Field(4.0, gt=0.0)
    wall_ratio: float = Field(0.15, ge=0.0, le=1.0)
    blood_label: int = 5
    wall_label: int = 4
    profile_power: float = Field(2.0, ge=0.5, le=20.0)


class FlowConfig(BaseModel):
    """Blood optical properties, diffusion, and vascular geometry sources."""

    blood_particle_diameter_um: float = Field(6.0, gt=0.2, le=20.0)
    blood_particle_n: float = Field(1.42, ge=1.0, le=2.5)
    blood_n_medium: float = Field(1.36, ge=1.0, le=2.0)
    blood_density_um3: float = Field(4.0e-3, ge=0.0)
    blood_mu_a_mm_inv: float = Field(0.4, ge=0.0)
    blood_mu_s_override_mm_inv: float | None = Field(None, ge=0.0)
    blood_g_override: float | None = Field(None, ge=-0.99, le=0.99)
    wall_mu_s_factor: float = Field(1.35, gt=0.0, le=10.0)
    diffusion_um2_s: float = Field(10.0, ge=0.0)
    explicit_vessels: list[ExplicitVesselConfig] = Field(default_factory=list)
    stochastic: StochasticVesselsConfig = Field(default_factory=StochasticVesselsConfig)
    tree: VascularTreeConfig = Field(default_factory=VascularTreeConfig)
    external: ExternalModelConfig = Field(default_factory=ExternalModelConfig)


class MotionArtifactConfig(BaseModel):
    """Bulk tissue motion and phase jitter across the scan timeline."""

    enabled: bool = False
    pivot_um: tuple[float, float, float] = (0., 0., 0.)
    pose_csv: str = ""
    pose_table: list[tuple[float, float, float, float, float, float, float, float]] | None = None
    axial_resp_amp_um: float = Field(0.0, ge=0.0)
    axial_resp_hz: float = Field(0.25, gt=0.0)
    axial_cardiac_amp_um: float = Field(0.0, ge=0.0)
    axial_cardiac_hz: float = Field(1.2, gt=0.0)
    axial_drift_um_s: float = 0.0
    axial_vib_std_um: float = Field(0.0, ge=0.0)
    lateral_drift_x_um_s: float = 0.0
    lateral_drift_y_um_s: float = 0.0
    microsaccade_rate_hz: float = Field(0.0, ge=0.0)
    microsaccade_amp_um: float = Field(15.0, ge=0.0)
    phase_jitter_std_rad: float = Field(0.0, ge=0.0)


class EngineConfig(BaseModel):
    """Particle-fixed full-wave Monte Carlo engine settings."""

    n_photons_per_aline: int = Field(500, ge=16, le=200_000)
    max_scattering_order: int = Field(8, ge=1, le=32)
    n_anchor_wavelengths: int = Field(1, ge=1, le=64)
    include_fresnel_interfaces: bool = True
    # Residual field gains after beam and collection efficiency, unity until fitted.
    interface_field_gain: float = Field(1.0, ge=0.0, allow_inf_nan=False)
    ss_field_gain: float = Field(1.0, ge=0.0, allow_inf_nan=False)
    ms_field_gain: float = Field(1.0, ge=0.0, allow_inf_nan=False)
    dynamic_ms: bool = True
    separate_ss_ms: bool = False
    seed: int = 42
    n_threads: int = Field(0, ge=0, le=256)
    max_static_particles: int = Field(1_500_000, ge=1000, le=10_000_000)
    max_dynamic_particles: int = Field(300_000, ge=1000, le=3_000_000)


class ReconConfig(BaseModel):
    """OCT FFT reconstruction and external flow reconstruction provider settings."""

    model_config = ConfigDict(extra="ignore")

    window: WindowType = "hann"
    zero_pad_factor: int = Field(2, ge=1, le=8)
    dispersion_comp_beta2_fs2: float = 0.0
    dispersion_comp_beta3_fs3: float = 0.0
    provider: str = "pimlab_grpc"
    provider_endpoint: str = "127.0.0.1:50051"
    provider_timeout_s: float = Field(60.0, gt=0.0, le=600.0)
    result_cache_mib: int = Field(512, ge=0, le=1048576)
    flow_method: str = "dls_pim"
    motion_corr: MotionCorrMode = "common"
    algorithm_params: dict[str, Any] = Field(default_factory=dict)


class SimulationConfig(BaseModel):
    """Complete, self-contained simulation configuration."""

    name: str = "custom"
    source: SourceConfig = Field(default_factory=SourceConfig)
    optics: OpticsScanConfig = Field(default_factory=OpticsScanConfig)
    tissue: TissueConfig = Field(default_factory=TissueConfig)
    flow: FlowConfig = Field(default_factory=FlowConfig)
    motion: MotionArtifactConfig = Field(default_factory=MotionArtifactConfig)
    engine: EngineConfig = Field(default_factory=EngineConfig)
    recon: ReconConfig = Field(default_factory=ReconConfig)

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    def to_yaml(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
        return out

    def to_json(self, path: str | Path | None = None) -> str:
        text = self.model_dump_json(indent=2)
        if path is not None:
            out = Path(path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_yaml(cls, path: str | Path) -> SimulationConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)

    @classmethod
    def from_json(cls, path_or_text: str | Path) -> SimulationConfig:
        if isinstance(path_or_text, Path):
            return cls.model_validate_json(path_or_text.read_text(encoding="utf-8"))
        text = str(path_or_text)
        stripped = text.lstrip()
        if not stripped.startswith("{") and len(text) < 4096:
            p = Path(text)
            if p.exists():
                return cls.model_validate_json(p.read_text(encoding="utf-8"))
        return cls.model_validate_json(text)
