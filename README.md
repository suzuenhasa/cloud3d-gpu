> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# cloud3d-gpu

**100% Native C++/CUDA Pure-FP32 3D Volumetric Cloud Radiative Transfer Engine** — a zero-Python GPU replacement for legacy CPU Fortran 3D cloud radiative transfer codes (`SHDOM`, `MYSTIC`), plus an interactive offline WebGL2 3D volumetric viewer.

Reads raw **GOES-19 ABI Level-1B** (`0.64 μm` visible `C02` + `10.3 μm` thermal IR `C13`) NetCDF4/HDF5 granules directly in C++ via `libhdf5` (`0.233 s`), reconstructs parallax-corrected `1024 × 1024 × 64` (`512 × 512 × 16 km`) 3D volumetric cloud extinction grids **100% on GPU in `3.68 ms`** (`1,995×` faster than Python/SciPy), and traces **67.1 million 3D photons in `2.832 s`** on an **NVIDIA GeForce RTX 2070 (8 GB, `sm_75`)** with **`0` GPU FP64 SASS instructions**.

![cloud3d-gpu 6-Panel GOES-19 Great Lakes Comparison](assets/cloud3d_goes19_comparison.png)

---

## Highlights & Verified Benchmarks (NVIDIA RTX 2070, `sm_75`)

| Benchmark / Physics Check | Configuration | RTX 2070 GPU | CPU / Legacy Baseline | Result / Verification |
|---|---|---|---|---|
| **GPU FP64 SASS Audit** | `cuobjdump --dump-sass bin/cloud3d-gpu` | **`0` FP64 ops** | — | 100% pure FP32 + integer DDA (no 1/32× Turing FP64 bottleneck) |
| **3D vs 1D `trace_sun_tau` Exactness** | Uniform slab `τ = 10, SZA = 45°` | `14.17989` vs `14.17989` | Exact `14.17990` | **`max error = 7 × 10⁻⁶`** |
| **Homogeneous Slab Conservation** | Uniform cloud `τ = 10, g = 0.85, SZA = 45°` (`262K` phot) | `758 nm: 0.46498 vs 0.46926`<br>`760.6 nm O₂-A: 0.06905 vs 0.06954` | — | `O₂-A diff = 0.70%` (gated Russian Roulette `bounce ≥ 6, w < 0.25`) |
| **Native C++ GOES-19 HDF5 Read** | `libhdf5` cropped hyperslabs (`1202×731` C02, `311×193` C13) | **`0.233 s`** (C++ host I/O) | `7.34 s` (old Python/SciPy) | Zero Python in runtime |
| **GPU 3D Parallax + Voxel Build** | `1024 × 1024 × 64` Great Lakes (`2025-06-03 18:32 UTC`), 3D parallax `(-0.25, +1.25) km/km` | **`3.68 ms`** (`k_goes_pass1..3`) | `7.34 s` (old Python/SciPy) | **`1,995×` faster**, `23.4%` cloudy macro-cells |
| **Full `1024 × 1024` 3D Volumetric RT** | `500 m` resolution, `64 spp` = **`67.1M` 3D photons** | **`2.832 s`** (`23.69M phot/s`) | `1T: 0.080M phot/s`<br>`8T OpenMP: 0.374M phot/s` | **`~296×` vs 1T CPU**<br>**`~63×` vs 8T CPU** |
| **Native C++ S5P Reader + Pre-Screener** | `--s5p-l1b` + `--skip-clear 1` (3×3 macro-grid cloud mask) | **`0.415 s`** (`8,229 / 11,595` kept) | — | Skips `29.0%` empty clear-sky pixels on cloudy box (`70–90%` on clear scenes) |
| **Co-Located S5P `O₂-A + O₂-B`** | `8,229` screened TROPOMI px (`1024 spp × 2 [3D+1D]` = `16.9M` phot, Coupled Macro-Grid CRN) | **`1.638 s`** (`10.29M phot/s`) | — | Clear-sky noise **`std(ΔR_758) = 0.00051`** (below TROPOMI noise) |
| **Co-Located S5P `UV 354 + 388 nm`** | `8,229` screened TROPOMI px (`1024 spp × 4` = `33.7M` 3D Rayleigh+Cloud phot) | **`8.718 s`** (`3.87M phot/s`) | — | Exports `0.56 MB` 3-band `C3DC` v2 table |

---

## Architecture: How It Runs End-to-End Without Python

1. **Native `libhdf5` GOES-19 & S5P Readers (`src/goes19_hdf5_cuda.cuh`):**
   Opens raw GOES-19 ABI `C02`/`C13` NetCDF4 files directly via `libhdf5` hyperslab reads (reading only the target bounding box + 30 km parallax margin) and builds the `1024 × 1024 × 64` 3D cloud extinction grid and `64 × 64 × 16` macro-grid majorant entirely in GPU VRAM across three pure-FP32 CUDA kernels (`k_goes_pass1_parallax` → `k_goes_pass2_invert` → `k_goes_pass3_voxels`, `3.68 ms` total).
2. **Macro-Grid Cloud-Proximity Pre-Screening (`--skip-clear 1`):**
   Collapses the GPU macro-grid majorant into a 2D cloud-presence mask and skips Sentinel-5P footprints whose 3×3 macro-cell neighborhood (`~24 × 24 km`) has zero cloud extinction, preventing wasted Monte Carlo photons on clear-sky pixels.
3. **Two-Level L2-Resident Macro-Grid DDA (`64 × 64 × 16` = `256 KB`):**
   Photons traverse clear sky in a single macro-step via exact integer **Amanatides–Woo 3D DDA** with synchronized `(ix, iy, iz, tmx, tmy, tmz)` empty-cell skipping, and switch to **Woodcock null-collision delta-tracking** inside cloudy macro-cells.
4. **Correlated Equivalence-Theorem Simultaneous O₂-A/O₂-B Path-Length RT + Coupled Macro-Grid CRN:**
   Every scattered photon simultaneously accumulates its 758 nm continuum, 760.6 nm O₂-A core, and 687/688 nm O₂-B weights along each 3D trajectory, while marching 3D and 1D trajectories through the identical virtual `(mx, my, mz)` macro-cell grid with shared PRNG seeds to cancel Monte Carlo variance.

---

## Scientific Finding: Full-Orbit Sentinel-5P A/B Test (Why `cloud3d-gpu` Is Standalone)

We tested applying external geostationary GOES-19 `ΔR_3D = R_3D − R_1D` subtraction directly to real Sentinel-5P TROPOMI retrievals in [`disamar-gpu`](https://github.com/suzuenhasa/disamar-gpu) on **Orbit `39588` (`2025-06-03`)** — first on a tightly co-located `<60 s`-lag Great Lakes tile (`512 × 512 km`), and then honestly at **full pole-to-pole orbit scale**:

| Experiment Scale (Orbit `39588`) | Retrieval Mode | Sample `N` | Baseline 1D | `+ GOES-19 cloud3d (gain=1)` | Outcome |
|---|---|---:|---|---|---|
| **Local Tile (`<60 s` lag, Great Lakes)** | 3-Band `C4-IPA` Cloudy AAC | `828` | `CTH MAE = 1.35 km`, `Bright χ² = 217` | `CTH MAE = 1.26 km (-7%)`, `Bright χ² = 150 (-31%)` | Local tile helped sunlit walls, hurt shadow `χ²` (`213 → 506`) |
| **Full Pole-to-Pole Orbit (`±5 min` Full Disk lag)** | Clear-Sky O₂-A ALH | `140,367` | `MAE = 0.429 km`, `r = 0.864`, `χ² = 30.3` | `MAE = 0.496 km`, `r = 0.799`, `χ² = 33.2` | **Degraded** |
| **Full Pole-to-Pole Orbit (`±5 min` Full Disk lag)** | 3-Band `C4-IPA` Cloudy AAC | `87,955` | `CTH MAE = 0.761 km`, `r = 0.475`, `χ² = 459` | `CTH MAE = 0.927 km`, `r = 0.429`, `χ² = 595` | **Degraded** (`Bright χ² 382→263`, but `Shadow χ² 365→1,159`) |

**Why external geostationary subtraction fails at full-orbit scale:**
1. **Cloud advection over `±5 min` geostationary Full Disk lag:** At `10–20 m/s` mid-level winds, clouds drift `3–6 km` between GOES-19 Full Disk scans and the TROPOMI overpass — an entire TROPOMI footprint, misaligning shadow and sunlit-wall edges.
2. **Spectral mismatch:** 2-point `(758, 760.6 nm)` equivalence-theorem interpolation does not match all 127 line-by-line HITRAN O₂-A channels inside deep absorption cores, causing severe `χ²` blow-ups on shadowed pixels.

Accordingly, the `--cloud3d` hook was cleanly removed from `disamar-gpu`, keeping **`cloud3d-gpu` as a clean standalone 3D volumetric cloud RT engine and visualizer**, while `disamar-gpu` focuses on pure single-satellite L1B retrieval accuracy.

---

## Interactive WebGL2 3D Cloud Viewer (`web/cloud3d_viewer.html`)

Open [Cloud3D](web/cloud3d_viewer.html) directly in a browser with WebGL 2 and DecompressionStream support. The file includes the cloud data and map, so it works offline.

The Great Lakes scene covers 512 × 512 km and extends to 16 km altitude. The viewer averages the reconstructed GOES-19 field into 512 × 512 × 32 cells, each 1 km wide and 500 m tall. Scale bars apply at the camera target. Drag to orbit, Shift-drag to pan and scroll or pinch to zoom.

- **Explore** opens with low sunlight and optional illustrative cloud texture. Choose **Overpass** to restore the scene’s solar angles.
- **Compare** lets you drag a divider between independent-column lighting (1D IPA) and 3D shadows. Both sides use the same cloud field without the added texture.
- **Difference** highlights where the 3D view is darker in blue and brighter in orange. WebGL approximates the lighting for visualization. Use the CUDA solver for quantitative results.
- **Display** controls quality, vertical scale, density, the basemap and the altitude ruler. The viewer uses a smaller preview during interaction and refines it when motion stops.

To change the viewer, edit [the HTML template](scripts/cloud3d_viewer.html.in) and run `python3 scripts/build_3d_viewer.py` after building the scene. The [NASA Blue Marble](https://gibs.earthdata.nasa.gov/) image and [Natural Earth lake outlines](https://www.naturalearthdata.com/downloads/10m-physical-vectors/10m-lakes/) in `assets/` are for orientation only. They do not change the solver’s surface albedo.

---

## Quick Start & Reproducible Pipeline (Zero Python in Runtime!)

```bash
# 1. Build Pure-FP32 CUDA Engine with native libhdf5 (verifies 0 GPU FP64 SASS instructions)
./build.sh

# 2. Run 100% Native C++/CUDA GOES-19 3D Parallax + Voxel Build + 67.1M-Photon 3D RT
#    (Single command — reads raw NOAA GOES-19 ABI C02 & C13 NetCDF4 directly!)
./bin/cloud3d-gpu \
  --goes-c02 data/OR_ABI-L1b-RadC-M6C02_*.nc \
  --goes-c13 data/OR_ABI-L1b-RadC-M6C13_*.nc \
  --lat 44.5 --lon -83.0 --dx 0.5 --dz 0.25 --ut 18.548 \
  --spp 64 --img-out out/goes19_rt.bin --no-cpu

# Optional: add --s5p-l1b <S5P_RA_BD6.nc> --skip-clear 1 to also trace screened TROPOMI footprints
# Optional: add --scene-out out/goes19_orbit39588_scene.c3d to rebuild the offline WebGL2 viewer:
python3 scripts/build_3d_viewer.py
```

---

## Data & License

- **Code:** MIT License.
- **Satellite Data:** Public-domain NOAA GOES-19 ABI Level-1B/L2 (`noaa-goes19.s3.amazonaws.com`) and Copernicus Sentinel-5P TROPOMI (*"Contains modified Copernicus Sentinel data [2025]"*).
