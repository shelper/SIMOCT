# Forward simulation calibration and numerical verification

SIMOCT now shares a fixed reference plane between single scattering (SS) and multiple scattering (MS). The transport solver integrates each straight leg until a collision, escape or the detector. Face crossings do not consume scattering order. An exhausted traversal guard invalidates the acquisition. The configured maximum scattering order remains a deliberate model cutoff.

## Choose a detector

The **Source** tab and `source.detector_mode` accept two settings. Existing presets default to `relative`, which rescales the reference and noise for a target SNR on each B-scan. Choose `physical` to compare amplitudes across samples. The following illustrative settings use common relative power units.

```yaml
source:
  detector_mode: physical
  balanced_detection: true
  rolloff_db_per_mm: 4.0
  rin_level: 0.001
  detector:
    sample_power: 1.0
    reference_power: 2.0
    gain: 100.0
    offset: 0.0
    read_noise_std: 0.02
    shot_variance_per_power: 0.01
```

Powers are mean powers per spectral bin before the 50:50 combiner. The source envelope has mean one. A unit sample field returns the configured sample power. Balanced output is `offset + 2 gain Re(conj(Er) Es)`. Single-port output uses `offset + gain |Er + Es|² / 2`. The Gaussian noise approximation uses

```text
variance = read_noise_std² + shot_variance_per_power × detected_power
           + (gain × rin_level × reference_power_at_bin)²
```

For independent shot noise, detected power is the sum of both port powers for balanced detection or one port's power for single-port detection. RIN here is residual reference noise after any common-mode rejection. Zero noise coefficients give a deterministic detector. Physical mode ignores target SNR and the legacy reference ratio. Absolute units require measured power and conversion factors.

## Fit measured standards

Use matched acquisition settings, independently measured arm powers and unclipped repeats. The balanced calibration uses real spectra in acquisition order, with a stable phase within each group. Record dark frames with both arms blocked, reference-only series at two or more powers, and a known reflector at two or more distinct one-way optical delays with well-resolved fringes. Keep coupling constant as delay varies. Match the spectral envelope, sampling grid and dispersion to the experiment.

```python
import numpy as np
from octsim.calibration import fit_detector, fit_scattering_gains
from octsim.config import get_preset

cfg = get_preset("bm_scan_octa")
with np.load("standards.npz") as data:
    cfg.source.detector.sample_power = float(data["sample_power"])
    cfg.source.detector.reference_power = float(data["reference_power"])
    cfg.source = fit_detector(
        cfg.source,
        dark=data["dark"],                         # [repeat, k]
        reference_powers=data["reference_powers"], # [power]
        reference_only=data["reference_only"],     # [power, repeat, k]
        delays_um=data["delays_um"],               # [delay]
        reflector=data["reflector"],               # [delay, repeat, k]
        reflector_field=float(data["reflector_field"]),
    )
cfg.to_yaml("instrument.yaml")
```

Use at least two repeats and enough frames for stable variance estimates. The known reflector field is a magnitude relative to unit sample field at zero delay. The fit uses a common dark offset, noise variance versus reference power, and fringe quadratures versus optical delay. Inspect held-out reflectors for residual gain and roll-off errors before applying the fit to tissue.

## Tissue contrast and smooth standards

**Volume scattering is the default for the five supplied tissue presets.** The labels describe regional averages of extinction, index and scatterer properties. A step in a voxel label does not establish an optically smooth, normally oriented surface covering the beam. Treating every such step as a perfect specular coupling opportunity produces bright contours, especially around stair-stepped vessels. A strong reflected signal also shifts the display's 99.8th-percentile reference.

The tissue examples set `engine.include_fresnel_interfaces: false` and leave all three field gains at unity. This approximation keeps particle backscatter, optical delays, extinction, wall tissue and multiple scattering (MS). It neglects coherent interface echoes, interface transmission losses and ray bending. Use it for diffuse, weakly contrasting tissue with unresolved boundaries. It cannot predict specular glints or strong index steps. If an older saved setup treats a bulk label as a mirror, turn off **Engine → Coherent Fresnel reflections** and check the field gains before resimulating. Saved data and user configurations are unchanged.

For a flat calibration reflector or a phantom with known sharp boundaries, enable coherent Fresnel reflections. The bare engine keeps this option enabled for compatibility. It applies to *all* material transitions in the volume. Use `tissue.interface_rms_um = 0` for smooth surfaces. With an independently known RMS height variation σ within a beam spot, set **Tissue → Interface RMS**. This is separate from the resolved geometry in `surface_roughness_um`. For Gaussian height offsets the round-trip optical delay has standard deviation 2 n σ. The coherent field multiplier at each vacuum wavenumber is `exp(−2 (k n σ)²)`, with n on the incident side. See [rough-surface scattering, chapter 1](https://catalogimages.wiley.com/images/db/pdf/9781848214712.excerpt.pdf#page=23). This scalar normal-incidence model omits the angular distribution of incoherent surface scatter. It cannot separate a cover glass from diffuse internal boundaries in one run.

### What a vessel shadow verifies

For an on-axis point behind a tube in the single-scattering limit, let L be the one-way blood chord in mm and Δμₜ the change in absorption plus scattering in inverse mm. Against a matched-index reference, the two-pass field ratio is `exp(−Δμₜ L)`, the power ratio is `exp(−2 Δμₜ L)` and the shadow depth is `8.686 Δμₜ L` dB. The [regression tests](tests/test_tissue_contrast.py) use 40 and 80 µm chords and separate absorption, scattering and combined changes. They check complex field, linear reconstruction and phase before display normalization. An additional test checks that adjacent undulating layers share a boundary throughout the volume.

The ballistic result does not constrain total contrast after MS. Long optical paths can add signal beneath blood vessels. [Kalkman et al.](https://pubmed.ncbi.nlm.nih.gov/22421380/) measured the effect of MS on OCT attenuation in flowing blood. Realistic quantitative tests need blood properties appropriate for the wavelength, hematocrit and flow. The illustrative coefficients in the presets are uncalibrated. For material inputs see [Bosschaart et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3953607/). Validate against held-out tube diameters and measured depth profiles using a fixed instrument, matched focus and the same reconstruction. Record both raw intensities and normalized images.

## Calibrate scattering separately

All three field gains in **Engine** default to unity. SS uses incident Gaussian intensity, particle cross section and collection probability. MS assigns each launch 1/N incident power and sums path fields with 1/√N weighting. Both integrate the angular density in inverse steradians over the same acceptance cone. Specular returns use the normal-incidence Fresnel field coefficient. The old interface and MS multipliers of 0.05 and 0.15 have been removed. The [Mie efficiency API](https://miepython.readthedocs.io/en/latest/_modules/miepython/core.html) takes absolute particle index when given a medium index. SIMOCT invalidates earlier cached efficiencies.

Particle caps compensate field weights for thinning to preserve expected diffuse power. Thinning still changes speckle realization and may affect sparse regions. Check cap sensitivity. Setting particle density to zero removes explicit scatterers. Set any bulk scattering override to zero too for a purely absorbing material.

1. Set interface gain from the ratio of measured to predicted isolated interface field after instrument calibration. Disable interfaces in the following diffuse standards.
2. Set `engine.separate_ss_ms = true` and simulate matched dilute beads and slabs with unit field gains. Average squared magnitudes of `FullWaveMCEngine` fields across independent speckle realizations. Express measured, background-subtracted powers in the same units and bandwidth.
3. Use dilute beads with negligible MS to constrain SS first. Vary slab thickness and concentration independently. Verify the ensemble interference cross term is negligible before using the additive power fit. Keep at least one slab for independent validation.

```python
with np.load("ensemble_powers.npz") as p:
    cfg.engine = fit_scattering_gains(
        cfg.engine,
        dilute_ss_power=p["dilute_ss_power"], dilute_measured=p["dilute_measured"],
        slab_ss_power=p["slab_ss_power"], slab_ms_power=p["slab_ms_power"],
        slab_measured=p["slab_measured"],
    )
cfg.to_yaml("calibrated.yaml")
```

These arrays are paired 1D vectors across experimental conditions. A single intensity measurement cannot identify both gains. The engine still sums SS and MS **coherently**.

## Reproduce the numerical study

```bash
uv run python -m octsim.validation --seeds 64 > forward-study.json
```

This is a numerical reference, with no measured instrument data. Seeds 101–164 use 20 lines at 100 kHz, 128 spectral samples, 1,300 nm, 1,024 launches per line and order 8. The 120 × 80 × 220 µm region has aligned planar interfaces and a smooth spatially varying index. Each seed reuses identical particles and photon streams across all grids. The 1.25 µm grid serves as the finer reference.

| Isotropic spacing | Absolute total power error (dB) | Total field correlation error | MS correlation error | Decision |
|---|---:|---:|---:|---|
| 10 µm | 0.0183 ± 0.0038 | 0.01352 ± 0.00131 | 0.01866 ± 0.00185 | Exceeds MS uncertainty criterion |
| 5 µm | 0.0078 ± 0.0017 | 0.00332 ± 0.00063 | 0.00462 ± 0.00074 | Coarsest passing grid |
| 2.5 µm | 0.0038 ± 0.0007 | 0.00094 ± 0.00013 | 0.00085 ± 0.00019 | Pass |

Values are means ± 95% Student-t half-widths for paired errors. Each upper bound must be below 0.5 dB and 0.02 for SS, MS and the sum. Correlation error is the magnitude of one minus the normalized complex inner product. The 5 µm result is specific to this region. Recheck small vessels, rough interfaces and other optics separately.

At 2.5 µm and order 8, the MS power relative standard error was 17.5%, 17.8% and 6.6% at 256, 1,024 and 4,096 launches. At 1,024 launches, orders 4, 8 and 12 yielded mean MS powers of 7.57, 7.66 and 7.66 × 10⁻⁶. Grid agreement alone does not establish photon convergence. The study also reports dilute and turbid slab powers and their standard errors.

### Comparison with the original BM case

At 100 kHz, the P0 version of `bm_scan_octa` (smooth interfaces, unity gains) with two repeats, diffusion and bulk motion disabled, seeds 101–103, and 300 or 1,200 launches per line produced **−28.5 to −25.6 dB** first-scan MS/SS power ratios. Baseline `b4a2e2d` produced −75.9 to −70.6 dB. This is an unweighted ratio of summed field powers over the entire scan, including interface reflections in SS. The change quantifies the effect of the normalization corrections. Local blood scattering requires a separate measurement.

**Scope.** No physical detector or scattering gains have been inferred from these simulations. The [P1 model and validation](P1_FORWARD.md) add short-lag motion at MS collisions and document the failure observed at 8 ms. Angle-dependent refraction remains future work.
