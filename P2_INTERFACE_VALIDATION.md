# SIMOCT P2 · Optical interfaces and physical validation

[Forward plan](SIMOCT-forward-plan.md) · [P0 calibration](FORWARD_CALIBRATION.md) · [P1 motion and MS](P1_FORWARD.md)
Planning document, 28 December 2026. Baseline is the SIMOCT working tree at `816f19b` plus the local P1 and tissue-contrast changes. **No matched instrument or phantom measurements were available.** All acceptance limits below are proposed engineering targets.

## Decision and scope

**Test geometry and collection separately.** Make adjacent layers share a boundary, then measure how tilting a smooth reflector changes the light coupled back into the detector. These tests address false bright edges directly. Add ray bending and multiple-scattering boundary physics only where a simpler model misses a specified observable.

The primary output is the raw optical coherence tomography (OCT) interferogram with synchronized physical truth. Keep the existing scan, particle, motion, detector and export paths. Use one frozen reconstruction only as a diagnostic for rim brightness and shadows. Leave OCTLAB algorithms, GUI display normalization, Blender, polarization propagation and a full wave solver outside this project.

| Priority | Deliverable | Decision before moving on |
|---|---|---|
| P2.0 | Geometry audit, reference scenes and component measurements | Fix phantom defects first. Freeze a reproducible baseline. |
| P2.1 | Tilted plane, then curved wall, with measured or predicted return coupling | Stop here for scenes that meet the error budget with straight paths. |
| P2.2 | Optional refraction and transmission on single-scattering (SS) paths and truth rays | Enable only for supported surfaces and failing geometries. |
| P2.3 | Conditional multiple-scattering (MS) boundary transport | Proceed only if the remaining discrepancy is attributable to MS. |
| V0–V4 | Independent instrument, slab and tube measurements | Qualify each observable, wavelength and lag separately. Preserve failed and untested cases. |

Start V0 instrument characterization alongside P2.0. V1 supplies the angular response for P2.1. The V1 plate and V2–V3 scattering and flow results decide whether P2.2 or P2.3 is justified. Reserve V4 for a locked model.

## 1. Evidence that sets the priorities

### Findings in the current checkout

- **Geometry.** [Layer generation](src/octsim/phantom/tissue.py) perturbs the next layer's top independently of the preceding bottom. Positive offsets can leave background between layers. Negative offsets can overwrite the preceding layer. The table counts label-zero voxels with nonzero material both above and below in the final [phantom preview](src/octsim/phantom/scene.py). The count is a geometry diagnostic. Exclude intentional cavities in external phantoms.
- **Collection.** [The interface loop](src/octsim/engines/monte_carlo.py) evaluates normal-incidence Fresnel amplitude with zero radial offset and unit direction cosine. A smooth plane rotated about the focal spot returned the same RMS SS field, **0.025641**, at 0°, 0.25°, 0.5°, 1°, 2°, 5° and 10°. The [existing tilted-point test](tests/test_acquisition.py) disables Fresnel and verifies a straight optical path. It cannot detect this angular error.
- **Transmission.** The interface loop multiplies deeper interface returns by accumulated transmission. The explicit particle and [free-path transport](src/octsim/engines/transport.py) paths integrate extinction without that same interface throughput. Quantify the difference before extending it everywhere.
- **Appearance.** The [contrast regression](tests/test_tissue_contrast.py) protects seed 42 against the earlier roughly 16 dB bright vessel rims. The revised preset gives 0.19/0.51 dB rim excess and 2.60/3.05 dB shadows. Its 0.25 µm unresolved RMS and 0.35 MS field gain reproduce a prior synthetic appearance. Keep them as controls. They are not measurements of wall roughness or the instrument.

| Preview and seed | Columns with internal background | Internal voxels | Axial pitch |
|---|---:|---:|---:|
| `doppler_tilted_vessels`, 42 | 1,186 / 6,400 | 1,204 | 5 µm |
| `bm_scan_octa`, 101 | 963 / 5,760 | 966 | 5 µm |
| `retinal_840nm`, 840 | 2,989 / 5,760 | 3,709 | 4 µm |

For the reflector check use a single A-line, 128 spectral samples, 1.30 µm center wavelength, 10 µm waist, 1.33 → 1.40 index step, pivot and focus at (0, 0, 20) µm, rotation about y, and a 5 µm grid. Set volume scattering, absorption, index fluctuations, both roughness terms, roll-off and noise to zero. Measure `norm(e_ss)/sqrt(n_k)` before detection. Save the original straight-mode result as a compatibility test.

### Why angular collection comes first

For an ideal Gaussian mode at its waist, a plane tilt θ deflects the return by 2θ. Integrating the linear phase ramp over the Gaussian spot gives a small-angle **power** overlap of approximately `exp[−(2π n w₀ θ / λ₀)²]`, with θ in radians and w₀ the 1/e² intensity radius. The example above predicts losses of **1.37, 5.47 and 21.87 dB** at 0.5°, 1° and 2°. Use this [Gaussian overlap calculation](https://www.mdpi.com/3042-7886/2/4/14) as a screening test near focus. Verify with a measured angular sweep and independent pupil integration before extrapolating to curved or defocused tissue.

By contrast, the current roughness factor alone reduces the coherent return by about **45 dB at 1.30 µm** and **107 dB at 840 nm** for n = 1.33 and σ = 0.25 µm. A tilted-wall test at that roughness can conceal an angular error. Begin at σ = 0, then introduce independently characterized roughness.

For a plane interface use Snell's law, `n₁ sin θᵢ = n₂ sin θₜ`. At a plane L = 500 µm along the surface normal beyond the crossing, the lateral separation from a straight ray is `L |tan θᵢ − tan θₜ|`. The last column compares unpolarized Fresnel power reflectance with normal incidence, before collection losses.

| n₁ → n₂ | θᵢ | θₜ | Separation | Change in reflectance |
|---|---:|---:|---:|---:|
| 1.36 → 1.38 | 5° | 4.927° | 0.64 µm | <0.001 dB |
| 1.36 → 1.38 | 10° | 9.854° | 1.32 µm | 0.004 dB |
| 1.36 → 1.38 | 20° | 19.698° | 2.98 µm | 0.073 dB |
| 1.33 → 1.40 | 10° | 9.495° | 4.54 µm | 0.004 dB |

A 10 µm waist with a 0.1-waist tolerance flags both 10° cases for a refraction test. Repeat with the actual layer thickness and all interfaces. Parallel faces can cancel angular deviation while retaining displacement. Compare phase only for paths joining the same endpoints. Rays hitting different particles cannot establish a phase error.

## 2. Implementation sequence and numerical gates

### P2.0 · Establish trustworthy geometry and observables

1. **Freeze controls.** Record revision, working-tree patch and untracked source hashes, resolved config, phantom ID, evaluated trajectory, detector settings, seeds and software versions. Run the current [P0 convergence study](src/octsim/validation.py), [P1 MS check](src/octsim/ms_validation.py) and tissue contrast tests unchanged. Archive fields and optical-depth masks before altering geometry.
2. **Use one physical surface per contact.** Generate ordered boundary height maps once, reuse each boundary on both sides, and label half-open intervals. Test zero gaps, positive thickness, no unintended overlaps and no extra material crossings before vessel insertion. Flag impossible or under-resolved layers. Keep a versioned option to replay old geometry. Compare old and corrected phantoms explicitly, since changing labels can change particle sampling even with the same seed.
3. **Start analytic.** Use the known plane normal and the cylinder's radial normal away from end caps. For generated layers use gradients of the shared height maps in physical units. For segmented volumes evaluate a local surface fit or per-region signed distance in physical coordinates against known cylinders at several grid orientations. Reject unresolved wall pairs and ambiguous junctions from the supported domain. Do not interpret a voxel face, a change of `dn` within a continuous material, or a simulation-box edge alone as a physical reflector.
4. **Separate contributions before fitting.** The existing `e_ss` contains interface and particle fields. With the current implementation, difference paired complex fields with interface gain 1 and 0 while holding the scene and random streams fixed. Once transmission is active, suppress only the scored specular field in the control. Optionally export `e_interface` in diagnostic runs, keeping `e_ss` backward compatible. Verify `E_total = E_interface + E_diffuse_SS + E_MS` including phase. Record interference cross terms alongside component powers.

**Compatibility.** Record the selected interface model in [EngineConfig](src/octsim/config/schema.py) and exports. Default older configurations to the original straight model. Keep the detector, field gains and `dynamic_ms` independent of model selection. Reject unsupported combinations before tracing or label a diagnostic run explicitly. No per-A-line switching. Keep new boundary buffers and diagnostics optional.

**Exit.** Each generated continuous stack has zero internal background before vessel insertion. The plane and cylinder fixtures agree with analytic crossing order and material identity. Measured normal and crossing errors must pass the optical budgets below under refinement. If a volume fails, fix sampling or mark its geometry unsupported before changing gains.

### P2.1 · Model the return accepted by the instrument

- Add a small, independently testable surface-interaction routine beside [geometry.py](src/octsim/engines/geometry.py). Use physical hit position, oriented unit normal, medium pair, path direction and wavelength. Keep the [beam model](src/octsim/optics/beam.py) responsible for coupling to the pupil. Preserve the existing aligned fast path and expose the candidate as an opt-in mode.
- Compute reflected direction and the signed Fresnel field. Check s and p independently against the [Fresnel equations](https://www.rp-photonics.com/fresnel_equations.html). Use a consistent transverse basis and recover `(n₁−n₂)/(n₁+n₂)` at normal incidence. Define a scalar channel for coherent runs. Use `(Rₛ+Rₚ)/2` only for unpolarized power comparisons. Keep polarization transport deferred.
- For a smooth plane compare the complex overlap with a numerical integral over the illuminated footprint. Include lateral shift, angular mismatch and defocus once. For curved walls, compare a tangent-plane estimate with coherent integration over surface patches. Refine the footprint until change is below 0.1 dB and 0.01 rad on supported returns. Adopt the more expensive integration only where the tangent plane fails.
- Separate resolved shape from unresolved height variance. For a locally planar surface with Gaussian **normal** height fluctuations, test the coherent multiplier `exp[−2(k n₁ σ cos θᵢ)²]` against sampled height realizations. Avoid counting resolved shape twice. Missing coherent power is not automatically transmitted or reassigned to volumetric MS. Track the unmodeled diffuse surface component as a limitation.
- Validate a matched-index control, both index directions, ±tilts, translation about a fixed pivot, near-critical incidence, total internal reflection and opposite azimuths. At normal incidence reproduce the smooth-reflector complex field and the existing roughness test. Check power conservation `R + T = 1` for a lossless smooth boundary to 10⁻⁸ in double precision, including the transmitted flux factor. Test zero transmission under total internal reflection.

**Exit.** At focus the normalized angular response agrees with the independent overlap integral to 0.1 dB where the reference is within 30 dB of peak. Report weaker returns against an absolute floor. Pass the V1 tilt and defocus sweep before treating a coupling parameter as calibrated. If the response is wrong, isolate the pupil and surface normal before adding refraction.

### P2.2 · Add refraction only where it changes the target

Trigger a refracted reference comparison when estimated displacement exceeds **0.1 local beam radii**, the predicted two-way throughput difference exceeds **0.1 dB**, or tilt-dependent position or phase residuals survive P2.1. Implement the following in order.

1. Use an independent layered-plane solution as the reference. Solve the entry point for a fixed particle and launch or receiver position by Snell's law. Compare the straight model and reference across depth and incidence. Include a point behind a slab, a wedged slab and a cylinder with two wall surfaces.
2. Share the accepted path geometry between [particle scoring](src/octsim/engines/monte_carlo.py), interface returns and [truth sampling](src/octsim/motion/truth.py). Accumulate `Σ nᵢ ℓᵢ` on both legs with the signed exterior path exactly once per leg. Keep `exp(−i k OPL)`. Use reciprocal reverse paths only for coincident launch and receive modes. Recompute beam footprint and collection at the displaced position.
3. Use power-normalized field transmission per crossing. Two reciprocal crossings of a lossless interface give field factor `1−R`. Never apply it again through the existing interface multiplier. Separate suppression of specular scoring from transmission through the medium.
4. Reuse [pose transforms](src/octsim/motion/pose.py) at the actual exposure nodes. Save the bent central ray's lab coordinates, local direction and cumulative optical depth for truth. Check intrinsic Doppler against the local scattering vector and rigid motion against a finite difference of full path phase. Include a +50 nm axial translation and combined flow and rotation. Use phase index for bending and phase, and group delay for broadband depth. Quantify error from the current constant-index approximation before adding dispersion data. See the [OCT refraction and optical path study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9484446/).

**Exit.** For supported analytic fixtures target one-way optical path length (OPL) error ≤0.001 µm, differential phase error ≤0.01 rad at each tested wavelength, lateral error ≤0.1 local beam radii and field magnitude error ≤0.1 dB. The phase requirement can be tighter than the OPL limit. At 840 nm, 0.01 rad corresponds to only 1.34 nm of round-trip OPL. Assess phase only on a stable nonzero field. Keep straight transport wherever it meets all applicable limits.

### P2.3 · Escalate to MS only on evidence

Compare SS-only, frozen MS and dynamic MS on the same scene and trajectory. Require a residual in held-out development slabs or tubes that grows with optical thickness or tilt, remains outside uncertainty after V0–V2, and changes materially in a small independent MS reference. A failed 8 ms motion test alone does not justify refractive MS.

- Extend [trace_leg](src/octsim/engines/transport.py) to stop at an actual material boundary, retaining residual scattering optical depth. Grid crossings, transmission and reflection do not consume a volume scattering order. Carry absorption and OPL over every segment. Define a branch estimator with documented sampling probabilities and field weights. Compare against exhaustive low-order path enumeration to detect double weighting.
- Start with planar interfaces. Solve the last-event connection back to the pupil through all intervening layers. Include the change in accepted solid angle under refraction. Update the moving-collision phase using the actual incoming and outgoing directions, including the final event. Preserve paired streams where possible.
- Give reflected paths a separate boundary-event budget. Detect trapped paths, nonconvergent return solves and unsupported geometry explicitly. Report counts and unresolved power. Reject a benchmark with silent truncation or a mixed straight and refracted result presented as fully corrected.

**Exit.** Reuse the paired grid study at 10, 5, 2.5 and 1.25 µm on small curved and tilted regions. Preserve continuous geometry, particles and streams. Vary launches, scattering order and surface quadrature independently. Start with eight paired seeds, confirm with 64. For each supported component and the coherent sum, require the upper 95% bound on power error below 0.5 dB and normalized complex correlation error below 0.02. Check the finest grid against analytic geometry or an additional refinement. Report warm runtime, peak resident memory, thread count and failure counts against the same P1 workload. Benchmark the unchanged aligned path separately. Investigate a slowdown above 10% before merging.

## 3. Physical validation protocol

### Design and acquisition

Start with one 1,300 nm system at 100 kHz, or substitute the available instrument's measured settings before freezing the protocol. Use inert scattering phantoms. Treat 840 nm as a separate qualification. Use the existing physical detector, calibrated powers and measured k samples in acquisition order. Match focus, beam radius, integration time, scan spacing, sweep timing, flyback, reference delay and dispersion for every pair.

| Stage | Development measurements | Independent check and failure action |
|---|---|---|
| V0 · Instrument | Dark frames, reference-only at three powers, attenuated known reflector at five delays spanning usable depth. Measure lateral profile at focus and on either side. | Reserve a fourth power and two intermediate delays. If noise, spot size or roll-off fail, revisit the instrument before adjusting tissue. |
| V1 · Interfaces | Smooth plane at 0°, ±0.25°, ±0.5°, ±1°, ±2° about both axes. Repeat at focus and ±0.5 Rayleigh ranges. Scan a point grid behind a known parallel plate at 0°, 5°, 10° and 20°. | Hold back ±0.75°, a second plate thickness, a measured rough standard and a curved wall. A correct peak with the wrong angular width points to collection. A shifted grid points to geometry or refraction. |
| V2 · Scattering | Dilute beads for SS, then two independently measured scattering levels at three slab thicknesses for MS. Use matched blanks and several independent speckle realizations. | Reserve another concentration–thickness combination and one depth. Check attenuation slope and residual power versus depth. If the fit is unidentifiable, report a range and obtain another standard. |
| V3 · Flow | For example, 80 and 160 µm inner diameters, mean speeds 0, 1 and 5 mm/s, tube-axis angles 70° and 90° to the beam. Include reversal, static matrix, index-matched fill and scattering fill. | Compare wall, lumen and downstream tissue separately. Isolate shadowing with stationary fill before adding flow. A discrepancy confined to nonzero lag goes to motion validation. |
| V4 · Blind evaluation | Lock all settings and analysis masks. Acquire independent sessions with the reserved conditions below. | Report every condition with uncertainty. Any subsequent fit requires a fresh holdout. |

**Concrete tube split.** Reserve 120 µm, 3 mm/s and 80° entirely from development. At fixed wall material and depth, compare (120, 5, 70), (80, 3, 70), (80, 5, 80) and (120, 3, 80), in µm, mm/s and degrees. This separates diameter, speed, orientation and their interaction. Record actual inner and outer diameters, wall index, fluid index, scattering, absorption, temperature, beam location, tube depth and measured flow. Check [scene construction](src/octsim/phantom/scene.py) before comparing with a real capillary. Parametric walls inherit the deepest layer’s optical properties. Use the existing manifest wall region for independently measured materials, or add an explicit wall material only if the parametric workflow needs it. Use `v_mean = 4Q/(πD²)` with consistent units. Set `peak_velocity_mm_s = 2 v_mean` only for a confirmed fully developed parabolic profile. Distinguish tube-axis angle from local interface incidence.

**Sampling.** Start with at least three independent remounts on different sessions, 64 repeated spectra per static standard and ten independent lateral fields per scattering condition. Increase independent sessions if pilot precision is inadequate. Randomize acquisition order within a session, bracket each block with a stable reference and reserve whole sessions or specimens. Keep repeated lines from one sample together.

- On the instrument, acquire at least 4,096 consecutive parked-beam lines. At 100 kHz take lags of 1, 10, 100 and 800 intervals for 10 µs, 100 µs, 1 ms and 8 ms. For SIMOCT's paired-lag check, use `bm_scan_octa`, one A-line, two repeats, duty cycle 1 and `inter_bscan_dt_s` equal to each lag. Average independent pairs over seeds. Check the saved timestamps.
- The current config allows at most 64 repeats per position. For long time series and temporal spectra, first generate stationary detector noise directly with [apply_detector_model](src/octsim/engines/detector.py). If full optical time series are needed, add a continuous parked-beam sequence that retains particle, detector and random state across chunks. Concatenating restarted simulations creates false correlations.
- Separately collect matched BM scans at 2, 4 and 8 ms where feasible. At 128 lines and 80% duty the minimum at 100 kHz is 1.6 ms. Compare corresponding positions, never adjacent raster locations as a substitute for a parked-beam lag.
- Save raw samples, background recordings, k and time axes, stage pose, independent flow reference, units, saturation flags, specimen/session IDs and calibration IDs. Use the existing [dataset layout](src/octsim/io/dataset.py) and a small comparison manifest that links immutable recordings, simulation outputs, masks, configuration and analysis version.

### Fit in order and lock the parameters

1. Reuse [fit_detector](src/octsim/calibration.py) for balanced, unclipped, phase-stable spectra from V0. Its current fit assumes a common offset, a power-dependent variance and a linear roll-off in dB. Inspect wavelength-dependent and correlated residuals. A detector with a different acquisition chain requires an explicit transfer model. See [OCT sensitivity measurement methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC5330563/).
2. With the detector fixed, constrain beam coupling on the smooth plane and spot profile. Fit any residual interface gain at normal incidence. Determine roughness independently or from a separate multi-angle standard. A single peak cannot identify gain, tilt and roughness.
3. With interfaces suppressed or isolated, use [fit_scattering_gains](src/octsim/calibration.py) on unit-gain simulations. Verify that the ensemble SS–MS interference term is negligible relative to the power budget before fitting additive powers. Otherwise retain the coherent cross term in a separate fit or mark the split unidentifiable. Repeat the calibration after changing propagation physics.
4. Freeze parameters before the tube evaluation. Never fit roughness and MS gain jointly to the same vessel image. The tube checks transfer across conditions. An inert suspension supports claims only for that phantom. [Whole-blood OCT measurements](https://pubmed.ncbi.nlm.nih.gov/32341859/) motivate a separate assessment of multiple scattering.

### What to compare

Use detector units or a single independent calibration reference across runs. Keep the 99.8th-percentile display normalization out of the physical power analysis. Run measured and synthetic data through identical fixed k-resampling, windowing, dispersion and depth gates for secondary comparisons. No flow estimator is required.

| Observable | Measurement | Proposed physical agreement |
|---|---|---|
| Raw fringe power | Mean squared reference/background-subtracted fringe over the same spectral band, subtract independently estimated noise power, then take the simulated/measured ratio in dB | ≤1 dB at each held-out power and delay |
| Noise | Variance by spectral bin versus power and temporal power spectral density at fixed bins. Use the same sampling rate, window and record duration. | ≤10% variance error and ≤2 dB integrated power error in each predefined frequency band |
| Reflector and point target | Angular return relative to normal, axial and lateral FWHM, and centroid behind the plate | Angular response error ≤1 dB for quantifiable returns, ≤10% FWHM error, centroid error ≤0.25 measured FWHM on each axis |
| Tissue and vessel | Attenuation slope in a fixed depth interval, shadow depth and rim excess in registered masks | ≤10% slope error where identifiable, ≤1 dB shadow error and ≤2 dB rim error per tube |
| Complex dynamics | Regional correlation magnitude and phase at each matched lag | Absolute magnitude error ≤0.05 and wrapped phase error ≤0.10 rad on phase-supported regions |

**Vessel masks.** Register against measured tube geometry and independent fiducials. Define the lumen core, a wall band one measured resolution element wide, immediately downstream tissue, and flanking tissue at matching optical depths. Exclude overlaps with other vessels. Freeze these masks before comparing models. Use `10 log₁₀(mean flank power / mean downstream power)` for physical shadow depth. For rim excess subtract the flank 95th-percentile level from the wall 95th-percentile level in dB. Report wall width and bright-arc coverage as diagnostics. Keep the existing mean-of-dB image regression separate from this power-ratio endpoint.

**Dynamics.** For paired complex samples in each region compute

`g₁(τ) = Σ conj(E(t)) E(t+τ) / sqrt(Σ |E(t)|² × Σ |E(t+τ)|²)`.

Use the same pair set in all sums. Save complex values and pair counts. Compare the measured coherent signal with the simulated total through the same detector and processing. Internally report diffuse SS, interface, MS and their coherent sum. Only compare phase when both correlation magnitudes exceed 0.2 and the signal clears the predefined noise floor. Mark other values indeterminate. Include a static motion reference and report both original and reference-corrected results if correction is used.

**Long-lag restriction.** [P1's two-particle comparison](P1_FORWARD.md#ms-model-and-numerical-evidence) gave 0.00009 rad RMS at 10 µs, 0.901 rad at 1 ms and 1.789 rad at 8 ms for its example. Keep 1 and 8 ms as stress tests until a particle-resolved comparison and held-out measurements pass at those lags. A good whole-image correlation can be dominated by static tissue. Interface changes alone cannot resolve moving-path replacement.

## 4. Decision record and handoff

- **Set limits before unblinding.** Use V0 pilot repeatability, alignment uncertainty and target use to confirm or tighten the proposed margins. Specify regions, signal floors, PSD bands and exclusions up front. For example, at 100 kHz use 0.1–1, 1–10 and 10–45 kHz on sufficiently long dark and reference records. Keep clipped measurements, unidentifiable fits and missing support visible as failed acquisition or indeterminate results.
- **Quantify uncertainty.** Pair simulations by seed across model variants. Resample independent sessions, then specimens or fields within sessions, separately from simulation seeds. Propagate measured geometry, power, timing and flow uncertainties. Report per-condition signed bias and 95% intervals. For absolute-error criteria require the upper bound inside the margin. For signed differences require the full interval inside both margins. If uncertainty straddles a margin, acquire more independent data. Avoid treating pixels or overlapping time pairs as independent replicates.
- **Select the simplest supported model.** Compare the current model, repaired geometry only, angular collection, refracted SS and optional refracted MS on the same development cases. Keep the cheaper version when it passes. Where an upgrade is needed, require a paired improvement on the failing endpoint and preserve all passing endpoints. Evaluate the selected version once on V4. Never switch models per pixel or A-line to satisfy a threshold.
- **Release by scope.** Deliver a matrix by model, scan type, wavelength, geometry, speed and lag. Label each cell *numerically verified*, *physically validated within the stated range*, *failed* or *untested*. Include configuration hashes, calibration data, paired residuals, raw and fixed-scale B-scans, rim and shadow profiles, complex correlation curves, runtime and peak memory. Keep the current model selectable for replay.

### First implementation tasks

| Change | Regression or artifact |
|---|---|
| Audit [layer generation](src/octsim/phantom/tissue.py) and preserve shared surfaces in [scene construction](src/octsim/phantom/scene.py) | New layer-continuity tests on all five presets, zero-roughness controls and deliberately separated imported regions |
| Add planar and cylindrical reference fixtures alongside [acquisition tests](tests/test_acquisition.py) | Tilt-response curve, analytic intersections, no reflection for matched indices, and invariance under equivalent sample/beam poses |
| Extend [transport tests](tests/test_transport.py) only for triggered upgrades | Two-way throughput, reciprocity, residual optical depth, critical angles, finite-difference phase and a failure case for incomplete paths |
| Extend [calibration tests](tests/test_calibration.py) and [dynamic MS tests](tests/test_dynamic_ms.py) | Synthetic known biases, rejection of data leakage, lag and ROI checks, uncertainty and noise-floor behavior |
| Re-run [tissue contrast](tests/test_tissue_contrast.py) and [grid checks](tests/test_grid_convergence.py) | Review both wall and shadow metrics with component fields. Preserve historical thresholds in compatibility mode. Record any new baseline explicitly. |

The existing baseline can be rerun from the SIMOCT root. The first command passed 45 tests on this working tree. The new tests and bench datasets described above are pending.

```sh
.venv/bin/python -m pytest -q tests/test_tissue_contrast.py tests/test_transport.py tests/test_acquisition.py tests/test_calibration.py tests/test_grid_convergence.py tests/test_dynamic_ms.py
.venv/bin/python -m octsim.validation --seeds 64
.venv/bin/python -m octsim.ms_validation --bm
```
