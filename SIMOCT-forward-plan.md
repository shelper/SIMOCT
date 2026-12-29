# SIMOCT forward simulation improvement plan

[Research brief](research.md) · Baseline `b4a2e2d` · Planning only

**Goal.** Generate raw OCT interferograms and synchronized physical ground truth. Make it possible to change the sample, its motion, the scan or the instrument independently while holding the other three fixed.

**First milestone.** Verify optical paths and detector scaling. Calibrate single scattering (SS) and multiple scattering (MS) before adding motion to MS paths.

## 1. Four independent inputs to one forward engine

| Input | Physical responsibility | Reuse in SIMOCT |
|---|---|---|
| **Phantom** | Tissue geometry, material properties, scatterers, local flow and diffusion | [Scene construction](src/octsim/phantom/scene.py#L423), [importers](src/octsim/phantom/importer.py#L163) and particle sampling |
| **Global sample motion** | Rigid position and orientation of the whole phantom over time | [MotionTrajectory](src/octsim/motion/artifacts.py#L14) and existing translation models |
| **Scanning protocol** | Beam path, exposure windows, A-line times, repeats and flyback | [Scan timeline](src/octsim/motion/artifacts.py#L28) and B-scan, BM-scan and C-scan patterns |
| **OCT instrument** | Source, focusing optics, reference arm, spectral sampling, detector and electronics | [Spectrum](src/octsim/optics/spectrum.py#L73), beam model and [detector](src/octsim/engines/detector.py#L39) |

Keep [SimulationConfig](src/octsim/config/schema.py#L375), presets and [FullWaveMCEngine](src/octsim/engines/monte_carlo.py#L753). Separate scan timing, pose evaluation and clock jitter in the current trajectory builder. Preserve its output for existing callers.

### Phantom in local coordinates

Keep parametric layers and vessels, SWC/JSON centerlines and labeled volumes. For Blender or other mesh tools, voxelize closed geometry **once**, offline, with explicit overlap priority. A JSON manifest maps region IDs to refractive index, absorption and scattering coefficients, anisotropy or particle parameters, and a dynamics source. Record units, axes, origin and spacing. Use named HDF5 datasets for labels `[z,y,x]` and optional velocity `[component,z,y,x]` with components x, y, z in mm/s.

Reject unknown IDs in the new format, preserve optional index fluctuations and distinguish scattering from reduced scattering. Start with one moving blood class. Keep periodic segment flow. [Imported particles](src/octsim/phantom/scene.py#L374) currently retain their initial velocity through bends. Interpolate local velocity, integrate with midpoint steps, enforce walls and replace outflow at inlets. Preserve particle identities across chunks and repeats.

### Global motion with six degrees of freedom

Support two native sources, an analytic pose function and timestamped poses. Use the same convention for both.

```text
t_s, dx_um, dy_um, dz_um, qw, qx, qy, qz
```

Record a fixed pivot, reference pose and coordinate axes. Require increasing timestamps covering the acquisition. Interpolate translations linearly and unit quaternions by shortest-arc SLERP. Existing translation-only models use identity rotation.

**Blender animation is an optional external trajectory exporter.** A standalone script samples evaluated root transforms, converts units and axes, and writes the same pose table relative to the reference pose. Bake static scale into geometry once and reject shear or time-varying scale. SIMOCT needs no Blender runtime or additional motion engine. A Blender-designed phantom can use any native motion source.

### Scanning protocol and shared time base

Schedule stepped or continuous beam motion in the lab frame. Check repeat intervals against scan duration and flyback. The instrument supplies spectral sample offsets within each acquisition. Evaluate flow, rigid pose and beam position at the same physical times.

For pivot `c`, translation `d` and rotation `R`, first advance particles locally, then apply `x_lab(t) = c + d(t) + R(t)[x_local(t) − c]`. For efficiency, precompute poses in double precision and inverse-transform the beam, focus, pupil and detector into phantom coordinates. Reuse the grid and static particle index. Keep vertical column lookup for aligned beams. Tilt requires beam-aligned queries and optical path integration on both legs. Include the exterior path once per leg. Derive ground-truth velocity from the same transform, including rotation.

### OCT instrument and detector calibration

- **Relative mode** preserves the existing target-SNR behavior.
- **Physical mode** fixes incident and reference powers, responsivity, gain and read noise for the acquisition. Let shot noise depend on detected power and SNR emerge from the signal. Begin with consistent relative units. Claim absolute calibration only with measured power and detector conversion factors.
- **Spectral sampling** retains linear-in-k and linear-in-wavelength options. Add measured wavenumbers and sample times when available. Model sweep nonlinearity and clock jitter during acquisition. K-linearization and reconstruction remain in OCTLAB.

Save raw interferograms, actual sample coordinates, timestamps, poses, calibration settings, phantom identity and seeds through [dataset I/O](src/octsim/io/dataset.py#L44). Retain separate SS and MS fields for diagnostic runs.

## 2. Baseline evidence and remaining gaps

Retain both [transport passes](src/octsim/engines/monte_carlo.py#L480). SS uses explicit, continuously positioned particles. MS samples free paths, integrating optical depth and optical path length (OPL) across voxels. Collisions can occur inside a voxel.

| Read-only check | Measured | Why it matters |
|---|---|---|
| +50 nm axial displacement, flow and roll-off disabled, background n = 1.33, k = 4.89954 rad/µm | SS −0.652 rad, MS −0.326 rad | [MS](src/octsim/engines/monte_carlo.py#L630) counts exterior displacement on only one leg. |
| [Return path](src/octsim/engines/monte_carlo.py#L172) of 699 µm, n = 1.38, extinction 5 mm⁻¹ | At 2.5 µm spacing, OPL agrees with 964.62 µm within 0.00004 µm. At 1.25 µm, OPL drops to 881.82 µm and field amplitude is 1.30 dB too high. | A 512-step limit drops 60 µm. Outward traversal also has a 256-step limit. |
| Blood flow, 100 kHz, repeats 8 ms apart | Relative SS field change 8.87–9.18%. MS identical across repeats in all six runs. MS/SS power −75.9 to −70.6 dB. | Moving blood affects SS. MS lacks collision motion. Its weight needs independent validation. |
| Double the sample field with [balanced detection](src/octsim/engines/detector.py#L39) and noise off | Fringe RMS rises 4×. A fixed reference predicts 2×. | B-scan-dependent reference and noise obscure sensitivity changes. |

Flow check used [bm_scan_octa](src/octsim/config/presets.py#L274), 128 lines × 512 spectral samples, seeds 101–103, and 300 or 1,200 launches/line. Diffusion, bulk motion and detector noise were disabled. Power ratio = `10 log₁₀(Σ|E_MS|² / Σ|E_SS|²)` across the first scan before detector weighting. This whole-scan ratio cannot predict local MS inside a vessel. [Whole-blood experiments](https://pmc.ncbi.nlm.nih.gov/articles/PMC7173878/) observed forward-scattering effects as shallow as 40 µm under their conditions.

## 3. When to simulate motion within one A-line

**Use one midpoint per line for the preset’s slow axial flow with a stationary beam.** Continuous raster scanning and swept acquisition need separate treatment. At 100 kHz the period is 10 µs. Exposure depends on the instrument.

Assume a full 10 µs rectangular spectral-domain exposure, λ₀ = 1.30 µm and n = 1.38. For constant internal axial velocity the phase span is 4πn|v_z|T/λ₀. The fringe amplitude factor is |sin(x)/x| for x equal to half the span. [Motion in frequency-domain OCT](https://pmc.ncbi.nlm.nih.gov/articles/PMC2752339/)

| Axial speed | Travel | Phase span | Fringe change |
|---:|---:|---:|---:|
| 1 mm/s | 10 nm | 0.133 rad | −0.006 dB |
| 5 mm/s | 50 nm | 0.667 rad | −0.162 dB |
| 10 mm/s | 100 nm | 1.334 rad | −0.654 dB |
| 20 mm/s | 200 nm | 2.668 rad | −2.749 dB |

- **Flow.** At 5 mm/s and 75° to the beam, axial speed is 1.29 mm/s and loss is 0.011 dB. Over 8 ms a particle moves 40 µm, four beam radii. Preserve particle identity across repeats. For D = 10 µm²/s, one-axis RMS displacement grows from 14 nm in 10 µs to 0.40 µm in 8 ms. Test the once-per-B-scan diffusion update at short lags.
- **Fast axial motion.** A proposed 0.1 dB loss tolerance gives thresholds of 3.94 mm/s at 1,300 nm and 2.54 mm/s at 840 nm for the same exposure and index. Above these, apply the analytic factor per SS particle for constant velocity.
- **Continuous raster.** At 800 µm over 128 lines, the beam travels 6.30 µm per period. Averaging the Gaussian field weight over this distance for a centered point at a 10 µm waist gives −0.56 dB. Compare sparse time samples with a refined exposure integral.
- **Swept source.** At 5 mm/s axially, phase spans about 0.67 rad in 10 µs. Evaluate phase and beam position at actual sample times t(k). The spectral-domain loss formula misses this phase ramp. Reuse paths and test time-block interpolation against per-sample evaluation on a small scene.

## 4. Phased plan and release criteria

Extend the [physics](tests/test_physics_engine.py#L120), [optical path](tests/test_scientific.py#L21) and [flow](tests/test_phantom_flow.py#L84) tests. The tolerances below are proposed targets, subject to instrument repeatability.

### P0 · Transport and calibration

1. **Fix path accounting.** Separate grid crossings from scattering order. Flag any path truncated by a safety limit. Use a fixed reference plane for both passes. Require the 50 nm check to agree within 0.01 rad and slab OPL within 0.001 µm. Include oblique rays and purely absorbing layers.
2. **Choose grid spacing experimentally.** Test 10, 5, 2.5 and 1.25 µm on a small region. Halving all axes costs 8× the voxels. Resample the same interfaces and index field, reuse identical particle coordinates and pair photon streams. Sweep photon count and order separately. Select the coarsest grid whose power and normalized field correlation differ from a finer reference by less than 0.5 dB and 0.02 respectively, with multi-seed uncertainty below those bounds.
3. **Calibrate in stages.** Use dark, reference-only and known-reflector spectra at multiple delays to fit gain, noise variance versus reference power and sensitivity roll-off. Verify 2× fringe scaling. Audit particle caps, angular probability per steradian, collection solid angle, photon normalization and the 0.05 interface and 0.15 MS field factors. Constrain SS with dilute beads, then vary thickness and concentration in turbid slabs. Total intensity alone cannot identify the SS/MS split.

### P1a · Extend and validate the four inputs independently

| Change one input | Acceptance check with the other three held fixed |
|---|---|
| Phantom | Compare a parametric tube with its exported equivalent. Check geometry, material IDs, velocity sign, zero-density controls and flux conservation through a bend. |
| Global motion | Match the baseline under identity motion. Reproduce the same rotating point with a function and a pose table. A 0.1° tilt at a 0.5 mm lever arm can move it 0.87 µm axially. Test combined translation and flow for double counting. |
| Scanning protocol | Verify repeat positions and timestamps. Refine exposure sampling until fringe amplitude and phase change by less than 0.1 dB and 0.01 rad. |
| Instrument | Replay an identical sample field through both detector modes. In physical mode check linear fringe scaling and noise variance versus power. Verify the swept-source phase ramp at the supplied sample times. |

Run the pose-table tests without Blender. Validate the optional exporter separately against a known rigid animation.

### P1b · Dynamic MS after P0 calibration

Start on the existing parametric tube so this work can proceed alongside P1a. Reuse shared photon streams. For short lags, accumulate `Δφ = k n (s_out − s_in) · Δr` at each moving collision under the engine’s negative OPL phase convention, including the last event toward the detector. Here s_in and s_out are unit directions, k is the vacuum wavenumber, and Δr is intrinsic displacement. Rigid motion already enters through geometry. Check zero flow, velocity reversal and common translation. Compare with a [particle-resolved reference](https://pmc.ncbi.nlm.nih.gov/articles/PMC11729287/) on a small volume. Paths can change as particles leave the beam or cross interfaces. Validate the approximation separately at 8 ms.

### P2 · Conditional interface upgrades

See the [detailed P2 plan and decision criteria](P2_INTERFACE_VALIDATION.md#2-implementation-sequence-and-numerical-gates). First check layer continuity and measure angular return from a smooth reflector. Keep the existing tissue-contrast regression as a separate check on vessel rims and shadows.

Retain normal-incidence Fresnel reflection initially. A 1.36 → 1.38 interface at 10° shifts a ray about 1.3 µm from the straight path after 0.5 mm, 13% of the example waist. Test tilted slabs against Snell/Fresnel predictions. Add angle-dependent transmission, refraction and return coupling where errors exceed tolerance. Defer full wavefront propagation and polarization.

### Physical validation

Follow the [instrument, phantom and blind validation protocol](P2_INTERFACE_VALIDATION.md#3-physical-validation-protocol). Lock the detector, interface and scattering parameters in that order. Distinguish the current appearance-matched presets from measured calibration. Evaluate short-lag flow and 8 ms stress tests separately.

Hold out a tube diameter, speed and tilt. Compare predicted and measured raw fringe power, noise spectra and repeat correlations. Internally compare normalized complex field correlation g₁(τ) for SS, MS and their coherent sum across lags. Report seed variability, runtime and memory. Without matched measurements, label results as numerically verified only.
