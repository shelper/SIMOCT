# SIMOCT motion, exposure and moving multiple scattering

P1 is numerically verified on synthetic standards. No matched flow phantom or instrument measurements were supplied. Keep the [P0 calibration procedure](FORWARD_CALIBRATION.md) for power, noise and field gains.

**Use dynamic multiple scattering (MS) for short-lag experiments.** In the reference below the first-order approximation breaks down by 1 ms. At 8 ms it has 1.79 rad RMS phase error. Repeated scans at this delay are useful for sensitivity tests only.

## Run and replay a moving scan

```python
import math
from octsim import get_preset, run_simulation
from octsim.io import save_dataset_h5, load_dataset_h5

cfg = get_preset("bm_scan_octa")
cfg.optics.n_bscan_repeats = 2
cfg.optics.scan_rate_hz = 100_000
cfg.optics.exposure_s = 8e-6
cfg.optics.exposure_samples = 5
cfg.optics.beam_motion = "continuous"
cfg.source.detector_mode = "physical"
cfg.motion.pivot_um = (0., 0., 300.)
cfg.engine.separate_ss_ms = True
cfg.engine.dynamic_ms = True

def pose(t):
    # Translation at 20 µm/s and rotation about +y at 0.6 rad/s
    return (0., 0., 20*t, math.cos(0.3*t), 0., math.sin(0.3*t), 0.)

result, phantom = run_simulation(cfg, pose_fn=pose)
print(result.ms_warning, result.ms_max_displacement_um)
data = load_dataset_h5(save_dataset_h5(result, "scan.h5"))
again, _ = run_simulation(data.config, phantom=phantom, trajectory=data.trajectory)
```

The HDF5 `acquisition` group and NPZ `acquisition_*` arrays contain evaluated positions, times, poses, interpolation weights, lab-frame rates, repeat indices and clock jitter. The configuration records the pivot, detector settings, measured sample clock and random seed. `phantom_id` fingerprints the realized scene. Keep the phantom inputs for replay. The saved trajectory replaces the original callback or CSV. Set `separate_ss_ms` to retain complex `e_ss` and `e_ms` before detector weighting. For an unbalanced detector the time average of sample power is evaluated separately from the coherent field average.

### Global motion

Use exactly one of the callback above, `cfg.motion.pose_table` with eight numbers per row, or `cfg.motion.pose_csv` with this header.

```csv
t_s,dx_um,dy_um,dz_um,qw,qx,qy,qz
0,0,0,0,1,0,0,0
0.1,0,0,2,1,0,0,0
```

The local and lab axes are right-handed with +z along the nominal beam. Use scalar-first unit quaternions relative to the phantom reference pose. Times must increase and cover the entire acquisition. Translation is linear and rotation uses shortest-arc SLERP. An explicit pose source takes precedence over the built-in artifact model. Independent line phase jitter remains available. The original translation model retains the P0 fixed-envelope approximation for small axial drift. Use explicit poses to include focal and collection changes.

Local particle motion precedes `x_lab = pivot + translation + R @ (x_local - pivot)`. Transport uses the inverse transform on the beam and pupil. Aligned single scattering (SS) uses a column integral. Tilted rays use straight chords through the voxel grid. Normal-incidence Fresnel coefficients remain an approximation. Refraction, polarization and angle-dependent transmission are outside P1.

`gt/velocity_mm_s` adds lab translation, rotational velocity and rotated local flow. `gt/intrinsic_velocity_mm_s` contains only the rotated flow. Ground truth samples voxel velocities on the central ray at mid-exposure. It includes the segment pulse factor. It excludes Brownian increments. Expected Doppler phase is a local axial estimate over one A-line period, with background index for rigid motion and local index for flow.

### Optional Blender export

```sh
blender -b scene.blend --python scripts/export_blender_pose.py -- Root pose.csv --substeps 4
```

The [exporter](scripts/export_blender_pose.py) samples the evaluated root at frames and subframes, subtracts the initial translation, removes the initial rotation, converts scene units to µm and maps Blender coordinates to `(x,-y,-z)`. Use the root's initial position in phantom coordinates as the pivot. Bake static scale into the mesh. Shear, reflected transforms and time-varying scale are rejected. Blender is optional. Run `python scripts/check_blender_export.py` in a separate Python environment with `bpy` to check the known animation. Tested with Blender 4.5.3 LTS.

### Scanning and instrument timing

- Zero exposure uses instantaneous line-start sampling by default. Rectangular exposures use Gauss–Legendre quadrature. The nominal beam coordinate is the exposure midpoint. Continuous motion advances by one scan pitch per A-line period. A repeat interval must accommodate all lines including flyback.
- Refine the exposure count for each experiment. Five nodes agreed with 13 or 17 in the tested moving-interface and Gaussian-point cases within 0.1 dB and 0.01 rad. For a single midpoint in a stationary stepped, balanced, SS-only scan with constant segment flow, zero diffusion and no power-dependent noise, the field includes a per-particle factor `sinc(k n v_z T)` where `sinc(x) = sin(x)/x`. This assumes constant coupling through the exposure. Other one-node cases use midpoint sampling alone.
- For a swept acquisition set `exposure_s = 0`. Supply `source.sample_offsets_s` in seconds from each line start and optionally `source.measured_k_rad_um` in acquisition order through YAML or Python. Both arrays have length `n_k`. Offsets must increase and fit in a line. Positive wavenumbers may increase or decrease strictly. With no offsets the measured k axis also works for simultaneous detection.
- `source.sweep_nodes` defaults to 8. The engine interpolates complex fields at the measured times. Set the count to `n_k` for the direct reference on small scenes. Runtime scales with node count and particle count. The stored interpolation weights require linear space in the spectrum size. Changing the integration times changes the Brownian realization, so disable diffusion for deterministic convergence tests.

### Local phantom

```python
import numpy as np
from octsim.phantom.manifest import PhantomManifest, Region

labels = np.zeros((40, 16, 64), dtype=np.uint16)
labels[12:20, 5:11, :] = 7
velocity = np.zeros((3, *labels.shape), dtype=np.float32)
velocity[0, labels == 7] = 2.0
inlet = np.zeros_like(labels, dtype=bool)
outlet = inlet.copy()
inlet[:, :, 0] = labels[:, :, 0] == 7
outlet[:, :, -1] = labels[:, :, -1] == 7
spec = PhantomManifest(
    volume="sample.h5", axes="zyx", velocity_units="mm/s",
    origin_xyz_um=(-160., -40., 0.), spacing_zyx_um=(5., 5., 5.),
    regions={7: Region(dynamics="blood", n_medium=1.36, number_density_um3=0.004,
                       mu_s_reduced_mm_inv=0.6, g_override=0.9)},
)
spec.save("sample.phantom.json", labels, velocity, inlet=inlet, outlet=outlet)
cfg.flow.external.enabled = True
cfg.flow.external.kind = "manifest"
cfg.flow.external.path = "sample.phantom.json"
```

The origin is the low corner of voxel zero. The JSON sidecar maps nonzero IDs to static tissue, one blood class and optionally one wall class. Label 0 is background. Use either scattering or reduced scattering with explicit anisotropy. The importer converts the latter using `μs = μs′/(1−g)`. The HDF5 arrays are integer `labels[z,y,x]`, optional `velocity[xyz,z,y,x]` in mm/s, optional index perturbation `dn[z,y,x]` and optional paired inlet and outlet masks. Unknown labels are errors. The exported `region_ids` maps source IDs to internal labels.

For offline geometry, call `voxelize_meshes(shape_zyx, spacing_zyx_um, origin_xyz_um, [(id, path), ...])` from the same module. Supply closed STL, OBJ or PLY meshes already expressed in local µm. Later meshes win overlaps. Only the resulting volume enters the simulation.

Imported particles use trilinear velocities and bounded midpoint steps. Walls retain tangential motion. With open boundaries, mark exposed inlet cells and the outlet layer. Entering an outlet replaces a particle at an inlet weighted by inward face flux. Without masks the lumen is closed. Native segments remain periodic. A shared chronological history advances diffusion at integration times, including within a B-scan, independently of spectral anchors and transport chunks.

## MS model and numerical evidence

`engine.dynamic_ms` defaults to true. Set it to false for the frozen-collision control. Photon streams are shared across repeats. In a blood voxel, the nearest initial particle to its center supplies the local displacement. Each event adds `k n (s_out − s_in) · Δr` to phase, including the final connection toward the detector. Rigid motion is included through geometry once. Fixed associations approximate the moving scatterers. They do not model path replacement, beam exit, changes of scattering amplitude or new particle identities after reinjection.

The GUI and exports report `ms_warning` if the largest tracked displacement exceeds one waist. This is a diagnostic only. Errors can become large before it triggers. The reference uses 1,024 pairs of explicit particles in a 5 mm/s transverse tube, fixed pair identities and a homogeneous optical index. It recomputes the three path lengths and Gaussian overlap after motion. This isolates the path approximation, leaving collision assignment and full transport for independent experimental validation. See the [particle-resolved OCT reference](https://pmc.ncbi.nlm.nih.gov/articles/PMC11729287/).

| Lag | Wrapped phase RMS (rad) | Relative field error | Reference g₁ magnitude | Approximate g₁ magnitude |
| --- | ---: | ---: | ---: | ---: |
| 10 µs | 0.000090 | 0.0046 | 0.99972 | 0.99973 |
| 100 µs | 0.0090 | 0.0473 | 0.97269 | 0.97375 |
| 1 ms | 0.901 | 0.979 | 0.16872 | 0.18592 |
| 8 ms | 1.789 | 1.046 | 0.03634 | 0.07356 |

Run `python -m octsim.ms_validation --bm` to repeat this check and measure whole-scan normalized field correlation magnitude. The [revised tissue preset](FORWARD_CALIBRATION.md#tissue-contrast-and-smooth-standards) uses contiguous layers, unity field gains and volume scattering without coherent interface returns. The BM test used five 128 × 512 scans at 100 kHz, 300 launches per line, no bulk motion or diffusion, and seeds 101–103. Values are mean ± sample SD against the first scan. Strong static returns dominate whole-scan correlations. These values cannot establish accuracy in a vessel.

| Lag | SS | MS | Coherent sum |
| --- | ---: | ---: | ---: |
| 2 ms | 0.997856 ± 0.000247 | 0.9762 ± 0.0126 | 0.996882 ± 0.000434 |
| 4 ms | 0.996907 ± 0.000352 | 0.9710 ± 0.0123 | 0.995667 ± 0.000543 |
| 8 ms | 0.995707 ± 0.000149 | 0.9660 ± 0.0116 | 0.994217 ± 0.000337 |

With three Numba threads and a warm compilation cache, transport took 2.59 ± 0.02 s per five-scan seed on the test host. Peak process RSS was 404 MiB for the three-seed BM check. The separate 64-seed grid study still selected 5 µm on the P0 slab. This spacing requires a new convergence check for different geometry and acquisition conditions.

## Live OCTLAB integration

P0 held Brownian motion fixed inside a B-scan. P1 advances it within the scan. A paired 256-line acquisition using the tilted-vessel preset, SS only, interfaces off and 45 dB relative SNR produced these live reconstructions with identical initial particles.

| Algorithm | No-diffusion AUC, D = 0 | AUC, D = 10 µm²/s | Sign accuracy, D = 10 µm²/s |
| --- | ---: | ---: | ---: |
| PSM | 0.826 | 0.808 | 95.4% |
| PIM | 0.802 | 0.774 | 93.9% |
| DLS-PIM | 0.830 | 0.877 | 95.9% |
| PIM CNN | 0.871 | 0.864 | 95.6% |
| Uni-PIM CNN | 0.867 | 0.928 | 96.0% |

These are single-realization observations using the corrected shared tissue boundaries. PIM AUC fell below its historical single-frame threshold when diffusion was enabled. The live regression keeps all original acceptance thresholds on the no-diffusion case. It separately checks signed flow in each vessel core with diffusion active. The particle tests check the short- and long-lag displacement variance independently.
