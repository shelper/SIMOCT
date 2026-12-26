# SIMOCT (`octsim`)

**Physics-based pure-Python OCT, Doppler OCT, OCTA, and 3D C-scan synthetic data generator**, refactored from [`OCTA_MC`](legacy/README_original.md) (Mao et al., *Biomed. Opt. Express* **16**(1), 142–158, 2025).

The original MATLAB + ANSI C implementation is preserved intact under [`legacy/`](legacy/).

## Key Features

- **Unified Particle-Fixed Full-Wave Monte Carlo Engine (`Numba` parallel)**:
  - **Pass 1 — Ballistic coherent single-scattering (SS)**: deterministic particle-fixed scatterer accumulation along the 3D Gaussian confocal beam with smooth radial interaction kernels, Beer-Lambert attenuation (vessel shadowing), Fresnel refractive-index interface reflections, and exact continuous intra-B-scan particle advection (`r(t_a)`).
  - **Pass 2 — Free-path multiple-scattering (MS)**: true `s = -ln(u)/μ_s` Monte Carlo random walk using Two-Term Gegenbauer (TT) scattering phase functions fitted to exact Mie theory (`miepython` JIT) with solid-angle-weighted confocal next-event estimation (NEE).
  - **Exact optical phase physics**: accumulates `exp(-1j * k * OPL)` in `float64` (fixing the legacy C code's `-i * sqrt(1 - cos^2)` phase-folding bug), yielding true Doppler phase shifts matching `-4π n v_z Δt / λ₀` to within ~1–3% in vessel cores.
  - **Fast CPU execution**: O(1) CSR voxel-to-particle spatial hashing + adaptive dynamic chunking + stratified low-discrepancy Gaussian pupil launch (`<1 s` warm run for a 256-A-line × 400-photon B-scan on a 6-core CPU).
- **Rich Configurable OCT & Vascular Physics**:
  - Light source: `λ₀`, FWHM bandwidth `Δλ`, spectral shape (`gaussian`, `super_gaussian`, `lorentzian`), `N_k`, `k_linear` (SS-OCT) or `lambda_linear` (SD-OCT), sensitivity roll-off, chromatic dispersion (`β₂`, `β₃`), balanced/unbalanced detection, shot/RIN/thermal noise.
  - Beam & scanning: beam waist `w₀` (or objective `f`, `D`), focal depth, scanning rate `f_A`, oversampling ratio `OS`, `bscan_doppler`, `bm_scan_octa`, and `cscan_3d` modes.
  - Turbid heterogeneous tissue: multi-layer stack with 3D correlated Gaussian Random Field (GRF) heterogeneity, surface roughness, and RI fluctuations.
  - Vascular geometry: explicit tilted vessels, stochastic populations (location/radius/3D Von Mises-Fisher orientation/Murray-coupled velocity distributions), procedural **3D Murray's-law branching vascular trees**, and external **`.swc` / `.json` centerline trees** or **labeled 3D volumes** (`.npy`, `.npz`, `.h5`, optional `.tif`/`.nii.gz`).
  - Motion artifacts: respiratory, cardiac, axial/lateral drift, vibration, Poisson microsaccades, and SS-OCT k-clock phase jitter.
- **Standalone PySide6 + pyqtgraph + PyVista Desktop Workbench (`octsim-gui`) — Maximizable Synced Quad-View**:
  - Single resizable **2×2 Quad-View** with collapsible parameter sidebar (`☰ Params`), **per-quadrant Maximize / Restore (`⛶` / `❐`, header double-click, or `Esc`)**, and global **Signal Type Sync** (`Intensity (dB)`, `Phase (rad)`, `Doppler / Flow`, `Structure + Flow Overlay`, `Ground Truth`):
    - **A-Scan**: dropdown for `Intensity (dB)`, `Interferogram I(k)`, `Phase (rad)`, `Doppler / Flow`, `Structure + Flow Overlay`, `Ground Truth`.
    - **B-Scan (X–Z)**: dropdown for `Intensity (dB)`, `Phase (rad)`, `Doppler / Flow`, `Structure + Flow Overlay`, `Ground Truth`, `Interferogram I(k, x)`, `SS / MS Intensity (dB)`, `Phantom Labels`.
    - **C-Scan (X–Y)**: signal dropdown + `Depth Section (z)` / `MIP (Slab)` / `AIP (Slab)` selector with adjustable slab thickness. When `N_y = 1`, shows the 3D phantom with the simulated B-scan's `Y` line highlighted.
    - **3D View (PyVista / VTK)**: classical ThorImage/Cirrus-style OCT 3D cube visualization with interactive rotate/zoom/pan, camera presets (`Iso`, `Top`, `Front`, `Side`, `Reset`), `Cube / Physical` aspect toggle, modes (`Cube Cutaway`, `Ortho Planes (A/B/C)`, `3D MIP`, `3D Composite`), plane overlay & opacity controls, vertical A-scan beam indicator, embedded simulated B-scan plane inside the 3D phantom when `N_y = 1`, and dedicated color-coded **A (X), B (Y), C (Z) slice sliders** synced bidirectionally with all other views.
  - Linked `(x, y, z)` crosshairs across all 4 views + real end-to-end progress bar (phantom build → MC chunks → OCT reconstruction → GT extraction → flow volume) running cleanly off the UI thread with instant cancellation.
- **Self-Describing Standard Outputs**: Exports standard HDF5 (`.h5`) and `.npz` datasets with raw interferograms, reconstructed complex OCT, structure (dB), optional SS/MS components, pixel-aligned ground truth, motion trajectories, and full JSON config provenance — readable by any downstream tool.

## Installation

Requires Python 3.11 or 3.12 (recommended via [`uv`](https://docs.astral.sh/uv/)):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[gui,dev]"
```

Optional TIFF/NIfTI 3D volume import support:

```bash
uv pip install --python .venv/bin/python -e ".[gui,io,dev]"
```

## Quick Start

### Launch the GUI Workbench

```bash
.venv/bin/octsim-gui
# or:
.venv/bin/octsim gui
```

### Run from CLI

```bash
# List built-in presets
.venv/bin/octsim presets

# Run a preset and export self-describing HDF5
.venv/bin/octsim run --preset doppler_tilted_vessels -o doppler.h5

# Run a custom YAML config
.venv/bin/octsim run configs/vascular_tree_3d_cscan.yaml -o tree_3d.h5
```

### Python API

```python
from octsim.config import get_preset
from octsim.io import run_simulation, save_dataset_h5

cfg = get_preset("doppler_tilted_vessels")
result, phantom = run_simulation(cfg)
save_dataset_h5(result, "doppler_bscan.h5")
```

## HDF5 Dataset Schema (`octsim-v1`)

| Path | Shape | Dtype | Description |
|---|---|---|---|
| `interferogram` | `(N_b, N_k, N_x)` | `float32` | Raw detected spectral interferogram `I(k, x)` |
| `complex_oct` | `(N_b, N_z, N_x)` | `complex64` | Reconstructed complex depth-resolved OCT field |
| `structure_db` | `(N_b, N_z, N_x)` | `float32` | Log-magnitude OCT structure (99.8th pct = 0 dB) |
| `ss_structure_db`, `ms_structure_db` | `(N_b, N_z, N_x)` | `float32` | Optional SS / MS decomposition (shared reference) |
| `flow_preview` | `(N_b, N_z, N_x)` | `float32` | Default flow preview computed with `config.recon` |
| `axes/z_opl_um`, `x_um`, `y_um`, `k_rad_um`, `lambda_um`, `t_s` | 1D / 2D | `float64` | Physical coordinate axes and exact A-line timestamps |
| `gt/tissue_labels` | `(N_b, N_z, N_x)` | `uint8` | OPL-aligned tissue labels (`0`=bg, `200`=wall, `201`=blood) |
| `gt/vessel_mask` | `(N_b, N_z, N_x)` | `bool` | Blood lumen mask |
| `gt/velocity_mm_s` | `(N_b, 3, N_z, N_x)` | `float32` | Ground-truth `(vx, vy, vz)` in mm/s |
| `gt/speed_mm_s` | `(N_b, N_z, N_x)` | `float32` | Ground-truth total speed `|v|` in mm/s |
| `gt/doppler_angle_deg` | `(N_b, N_z, N_x)` | `float32` | Polar Doppler angle relative to beam (`+z`) |
| `gt/expected_dphi_rad` | `(N_b, N_z, N_x)` | `float32` | Analytical `-4π n v_z Δt / λ₀` per adjacent A-line |
| `gt/motion_{dx,dy,dz}_um`, `gt/phase_jitter_rad` | `(N_b, N_x)` | `float64` | Injected bulk motion and clock jitter ground truth |

Full simulation parameters are stored in root attribute `config_json`.

## Built-in Presets (`configs/`)

- `doppler_tilted_vessels` — oversampled Doppler B-scan with opposing tilted laminar vessels + transverse control vessel.
- `stochastic_microvasculature` — `lambda_linear` SD-OCT dermis with random depth/size/orientation vessels (VMF + Murray-coupled velocities).
- `vascular_tree_3d_cscan` — 3D Murray's-law branching vascular tree with C-scan volume acquisition and microsaccade/cardiac/respiratory motion artifacts.
- `bm_scan_octa` — repeated B-scan OCTA acquisition comparable to legacy `OCTA_MC`.
- `retinal_840nm` — high-resolution 840 nm layered retinal phantom with dispersion mismatch.

## Running Tests

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -v
```

## Citation

If you build upon the particle-fixed Monte Carlo methodology originating in `OCTA_MC`, please also cite the original paper in [`legacy/README_original.md`](legacy/README_original.md): Mao et al., *Biomed. Opt. Express* **16**(1), 142–158 (2025).
