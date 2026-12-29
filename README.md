# octsim

**Physics-based pure-Python OCT, Doppler OCT, OCTA, and 3D C-scan synthetic data generator**, refactored from [`OCTA_MC`](legacy/README_original.md) (Mao et al., *Biomed. Opt. Express* **16**(1), 142–158, 2025).

The original MATLAB + ANSI C implementation is preserved intact under [`legacy/`](legacy/).

See [forward calibration and numerical verification](FORWARD_CALIBRATION.md) for detector modes, measured-standard fitting, field gains and the 64-seed grid study.

See [motion, exposure and moving multiple scattering](P1_FORWARD.md) for phantom manifests, six-axis trajectories, optional Blender export, measured sweep timing and replay. Dynamic MS uses a short-lag approximation. The 8 ms particle-reference test shows substantial error.

The five tissue presets use volume scattering with unity field gains. Turn on **Engine → Coherent Fresnel reflections** for explicit sharp interfaces such as planar reflector standards. The [tissue contrast guide](FORWARD_CALIBRATION.md#tissue-contrast-and-smooth-standards) explains the approximations, shadow tests and calibration requirements.

## Key Features

- **Unified Particle-Fixed Full-Wave Monte Carlo Engine (`Numba` parallel)**:
  - **Pass 1 — Ballistic coherent single-scattering (SS)**: analytical 2D Gaussian-beam confocal PSF accumulation along the 3D tissue volume with per-column optical path length and Beer-Lambert attenuation (vessel shadowing), Fresnel refractive-index interface reflections, and continuous intra-B-scan particle advection (`r(t_a)`).
  - **Pass 2 — Free-path multiple-scattering (MS)**: true `s = -ln(u)/μ_s` Monte Carlo random walk using Two-Term Gegenbauer (TT) scattering phase functions fitted to exact Mie theory (`miepython` JIT) with solid-angle-weighted confocal next-event estimation (NEE).
  - **Optical phase** uses `exp(-1j * k * OPL)` in `float64`. A moving axial point in a homogeneous medium has the Doppler phase shift `-4π n v_z Δt / λ₀`.
  - **Fast CPU execution**: O(1) CSR voxel-to-particle spatial hashing, adaptive dynamic chunking, and stratified low-discrepancy Gaussian pupil launch.
- **Rich Configurable OCT & Vascular Physics**:
  - Light source: `λ₀`, FWHM bandwidth `Δλ`, spectral shape (`gaussian`, `super_gaussian`, `lorentzian`), `N_k`, `k_linear` (SS-OCT) or `lambda_linear` (SD-OCT), sensitivity roll-off, chromatic dispersion (`β₂`, `β₃`), balanced/unbalanced detection, shot/RIN/thermal noise.
  - Beam & scanning: beam waist `w₀` (or objective `f`, `D`), focal depth, scanning rate `f_A`, oversampling ratio `OS`, `bscan_doppler`, `bm_scan_octa`, and `cscan_3d` modes (default 3D presets generate 16-frame C-scans with distinct B-scans along Y).
  - Turbid heterogeneous tissue: multi-layer stack with dense Poisson tissue scatterers, 3D correlated Gaussian Random Field (GRF) heterogeneity, surface roughness, and RI fluctuations.
  - Vascular geometry: explicit tilted vessels, non-overlapping stochastic populations (location/radius/3D Von Mises-Fisher orientation/Murray-coupled velocity distributions), non-overlapping procedural **3D Murray's-law branching vascular trees**, and external **`.swc` / `.json` centerline trees** or **labeled 3D volumes** (`.npy`, `.npz`, `.h5`, optional `.tif`/`.nii.gz`).
  - Motion artifacts: respiratory, cardiac, axial/lateral drift, vibration, Poisson microsaccades, and SS-OCT k-clock phase jitter.
- **Standalone PySide6 + pyqtgraph + PyVista Desktop Workbench (`octsim-gui`)**:
  - **Phantom / Simulation tabs** with smart config-fingerprinted caching (re-uses simulation results when settings are unchanged; highlights `↻ Re-run (settings changed)` on edits).
  - **Phantom and Simulation share** `Sync Signal`, `Fit View`, zoom, 3D camera perspective, and the physical region of interest. Each tab retains its own signal choices.
  - Click **`Set ROI`** and drag Z in A-Scan, X in B-Scan, and Y in C-Scan to preview the MIP/AIP slab and 3D crop. **`Confirm`** keeps the crop and hides the handles. **`Reset`** restores the full volume on both tabs. `Fit View` keeps the current crop.
  - Resizable **2×2 Quad-View** with a collapsible parameter sidebar (`☰ Params`) and per-quadrant maximize and restore (`⛶` / `❐`, header double-click, or `Esc`).
    - **A-Scan**: dual-axis depth A-line (left/bottom) and spectral interferogram `I(k)` (right/top) with independent `Signal` and `I(k)` toggles and synced horizontal value lines.
    - **B-Scan (X–Z)**: cross-sectional view synced with A-Scan (`x`, `z`) and C-Scan (`y`).
    - **C-Scan (X–Y)**: en-face view with `Depth Section (z)`, `MIP (ROI z)`, and `AIP (ROI z)` modes.
    - **3D View (PyVista / VTK)**: pure volumetric rendering (`3D Composite`, `3D MIP`) with camera presets (`Iso`, `Top`, `Front`, `Side`, `Reset`), continuous `↻ Spin`, `Cube / Phys` aspect toggle, opacity slider, and A/B/C section guide lines.
  - Simulation signal list: `Intensity (dB)`, `Intensity (linear)`, `Doppler` (server algorithm when connected, or pure-NumPy local Kasai PSM fallback when offline), and `Intensity / Doppler Overlay`.
  - Phantom signal list: `Tissue Labels`, `Axial Velocity (vz)`, `Flow Speed (|v|)`, and `Heterogeneity`, with physical `(x, y, z)` crosshair sync between Phantom and Simulation tabs.
- **Pluggable Flow Reconstruction Service Provider (`octsim.recon.provider`)**:
  - `octsim` focuses on physics-based OCT/Doppler/OCTA simulation, basic FFT (`interferogram → complex OCT`), ground-truth extraction, and visualization.
  - Flow reconstruction is delegated to registered `ReconstructionProvider` backends (`pimlab_grpc` for OCTLAB's gRPC service, or `none` for pure simulation mode). The Engine tab dynamically populates available algorithms solely from the connected server.
- **Self-Describing Standard Outputs**: Exports standard HDF5 (`.h5`) and `.npz` datasets with raw interferograms, reconstructed complex OCT, structure (dB), optional SS/MS components and flow volumes, pixel-aligned ground truth, motion trajectories, and full JSON config provenance.

### Reuse OCTLAB reconstruction results

In **Engine → Reconstruction Service Provider**, set **Result cache** to a size in MiB. The default is 512 MiB. Enter 0 to disable reads and writes. **Clear cache** deletes saved local results across endpoints, including when the server is offline. The budget is saved with the simulation configuration as `recon.result_cache_mib`. Use 0 and clear existing files on shared computers.

- SIMOCT caches successful OCTLAB B-scans, C-scans and repeated BM-scan results between runs. It still simulates the input when requested and checks the live catalog before reusing a result. A hit skips the scan upload and reconstruction. The GUI reports a cache hit when refreshing flow. Python clients can check `result.cached`.
- The key covers all complex OCT samples, array shape and dtype, endpoint, server revision and the normalized reconstruction request including the algorithm, sampling and repeat grouping. Changing display limits or dictionary key order does not require new reconstruction. Older servers without a revision use their service version, schema version and algorithm defaults. Clear the cache manually if such a server changes without a version bump.
- If a new result would exceed the limit, SIMOCT removes the oldest saved entries first. Reading an entry does not renew its age. Oversized entries, unavailable storage or low free space skip the write. Failed and cancelled requests are excluded.
- The files contain numerical output maps and metadata. Treat them as sensitive derived data. They are unencrypted and stored under `simoct/reconstruction-v1` in the user's cache folder (`$XDG_CACHE_HOME` or `~/.cache` on Linux, `~/Library/Caches` on macOS, `%LOCALAPPDATA%` on Windows). No raw OCT input is written by this cache.

### Adjusting image and volume contrast

After loading a phantom or simulation, select **Display ranges…** beside **Fit View**. Clear **Auto** on a signal, set its limits and click **OK**. Signed signals use a positive maximum and its negative minimum to keep zero at the center of the color scale. Recheck **Auto** to restore the calculated range.

The B-scan, C-scan and 3D views share these limits for the current window. Overlays use the dB and flow ranges together. Flow settings are separate for each algorithm and unit. Tissue labels use fixed categorical colors. Display changes leave the A-scan, reconstruction and exported data unchanged.

### Connecting to OCTLAB Reconstruction Service

In the OCTLAB desktop app, open **Service → Algorithm status…**, mark the desired methods **Stable**, and save. All methods start Experimental. Click **Connect / Refresh** in the Engine tab. The selected method's description appears below the selector. If the service has no published flow algorithms the GUI uses local PSM. Publish `dls_pim` to run the CLI example below.

SimOCT sends complex depth fields (`domain=field`) to OCTLAB. Each frame uses [depth pixels, A-lines] in C order with little-endian complex64 samples. The provider supplies the dimensions, byte count and sampling step automatically. For BM scans it also supplies the repeat count. The provider accepts schema 2.0.0 layouts with omitted order fields and earlier layouts with explicit values.

Start OCTLAB in another terminal.

```bash
cd /home/zyuan/Downloads/OCTLAB
uv run octlab serve --host 127.0.0.1 --port 50051
```

Then inspect available algorithms or run simulations directly from `octsim`:

```bash
uv run octsim recon-info --endpoint 127.0.0.1:50051
uv run octsim run --preset doppler_tilted_vessels --provider pimlab_grpc --alg dls_pim -o doppler.h5
```

## Installation (`uv`)

Requires Python 3.11 or 3.12 and [`uv`](https://docs.astral.sh/uv/):

```bash
# Core + GUI + dev tools (pytest, ruff, grpcio-tools)
uv sync --extra gui

# Include optional TIFF/NIfTI 3D volume import support
uv sync --extra all
```

## Quick Start

### Launch the GUI Workbench

```bash
uv run octsim-gui
# or:
uv run octsim gui
```

### Run from CLI

```bash
# List built-in presets
uv run octsim presets

# Run a preset and export self-describing HDF5
uv run octsim run --preset doppler_tilted_vessels -o doppler.h5

# Run a custom YAML config
uv run octsim run configs/vascular_tree_3d_cscan.yaml -o tree_3d.h5
```

### Python API

```python
import octsim

cfg = octsim.get_preset("doppler_tilted_vessels")
result, phantom = octsim.run_simulation(cfg)
octsim.save_dataset_h5(result, "doppler_cscan.h5")
```

## HDF5 Dataset Schema (`octsim-v1`)

| Path | Shape | Dtype | Description |
|---|---|---|---|
| `interferogram` | `(N_b, N_k, N_x)` | `float32` | Raw detected spectral interferogram `I(k, x)` |
| `complex_oct` | `(N_b, N_z, N_x)` | `complex64` | Reconstructed complex depth-resolved OCT field |
| `structure_db` | `(N_b, N_z, N_x)` | `float32` | Log-magnitude OCT structure (99.8th pct = 0 dB) |
| `ss_structure_db`, `ms_structure_db` | `(N_b, N_z, N_x)` | `float32` | Optional SS / MS decomposition (shared reference) |
| `flow_preview` | `(N_maps, N_z, N_x)` | `float32` | One map per input frame for single-frame methods or per slow-axis position for BM methods. NaN marks unsupported samples. |
| `flow_config_json` | scalar | JSON | Resolved reconstruction settings, including per-slice configurations for streamed volumes |
| `axes/z_opl_um`, `x_um`, `y_um`, `k_rad_um`, `lambda_um`, `t_s` | 1D / 2D | `float64` | Physical coordinate axes and exact A-line timestamps |
| `gt/tissue_labels` | `(N_b, N_z, N_x)` | `uint8` | OPL-aligned tissue labels (`0`=bg, `200`=wall, `201`=blood) |
| `gt/vessel_mask` | `(N_b, N_z, N_x)` | `bool` | Blood lumen mask |
| `gt/velocity_mm_s` | `(N_b, 3, N_z, N_x)` | `float32` | Ground-truth `(vx, vy, vz)` in mm/s |
| `gt/speed_mm_s` | `(N_b, N_z, N_x)` | `float32` | Ground-truth total speed `|v|` in mm/s |
| `gt/doppler_angle_deg` | `(N_b, N_z, N_x)` | `float32` | Polar Doppler angle relative to beam (`+z`) |
| `gt/expected_dphi_rad` | `(N_b, N_z, N_x)` | `float32` | Analytical `-4π n v_z Δt / λ₀` per adjacent A-line |
| `gt/motion_{dx,dy,dz}_um`, `gt/phase_jitter_rad` | `(N_b, N_x)` | `float64` | Injected bulk motion and clock jitter ground truth |

Full simulation parameters are stored in root attribute `config_json`. BM inputs must contain contiguous repeated frames at each slow-axis position. The BM preset uses inter-frame amplitude decorrelation. For BM output map i, use the group beginning at frame i × repeat_b. Raw axes and references retain all repeats.

The API preserves OCTLAB acquisition indices. Use finite samples for analysis. The seven reserved trailing positions and unsampled step-8 columns are missing on an unpadded grid. Only the viewer expands sparse columns and BM repeats. Short inputs below the 128-line minimum and incomplete step-8 blocks still need edge padding, which can influence nearby filtering.

To evaluate phase, pass the output unit and lag to `evaluate_flow_metrics`. For inter-frame phase also supply `repeat_interval_lines` from timestamps divided by the A-line period. Signed response maps have no phase MAE. The Doppler reference is a local flow prediction at motion-adjusted coordinates and excludes bulk motion and detector noise.

## Built-in Presets (`configs/`)

- `doppler_tilted_vessels` — 3D Doppler C-scan (`Ny=16`) with opposing tilted laminar vessels + transverse control vessel.
- `stochastic_microvasculature` — `lambda_linear` SD-OCT 3D C-scan (`Ny=16`) dermis with non-overlapping random vessels (VMF + Murray-coupled velocities).
- `vascular_tree_3d_cscan` — 3D Murray's-law branching vascular tree with C-scan volume acquisition and microsaccade/cardiac/respiratory motion artifacts.
- `bm_scan_octa` — repeated B-scan OCTA acquisition comparable to legacy `OCTA_MC`.
- `retinal_840nm` — high-resolution 840 nm layered retinal 3D C-scan (`Ny=16`) with dispersion mismatch.

## Development (Tests & Lint)

```bash
uv run ruff check src tests
QT_QPA_PLATFORM=offscreen uv run pytest -v
```

## Citation

If you build upon the particle-fixed Monte Carlo methodology originating in `OCTA_MC`, please also cite the original paper in [`legacy/README_original.md`](legacy/README_original.md): Mao et al., *Biomed. Opt. Express* **16**(1), 142–158 (2025).
