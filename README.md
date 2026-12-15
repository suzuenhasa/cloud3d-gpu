> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# cloud3d-gpu

**Pure-FP32 CUDA 3D Volumetric Cloud Radiative Transfer Engine** — a ground-up GPU replacement for legacy CPU Fortran 3D cloud radiative transfer codes (`SHDOM`, `MYSTIC`), plus a direct 3D Cloud Radiative Effect correction hook (`--cloud3d`) for [`disamar-gpu`](https://github.com/suzuenhasa/disamar-gpu) Sentinel-5P TROPOMI retrievals.

Reconstructs real 3D volumetric cloud extinction grids (`1024 × 1024 × 64` voxels = `512 × 512 × 16 km` at `500 m × 250 m`) directly from raw **GOES-19 ABI Level-1B** (`0.64 μm` visible + `10.3 μm` thermal IR, with exact 3D geostationary ellipsoid parallax correction), traces **67.1 million 3D photons in 2.91 s** on an **NVIDIA GeForce RTX 2070 (8 GB, `sm_75`)** with **0 GPU FP64 instructions**, and exports coupled **3-band** (`O₂-A 758/760.6 nm` + `O₂-B 687/688 nm` + `UV 354/388 nm` with exact 3D Rayleigh + cloud multiple scattering) radiative corrections for all `11,595` co-located Sentinel-5P TROPOMI pixels (`C3DC` v2, `0.79 MB`).

![cloud3d-gpu 6-Panel GOES-19 Great Lakes Comparison & Wired Orbit 39588 A/B Results](assets/cloud3d_goes19_comparison.png)

### Spatial Satellite Comparison: 3-Band `disamar-gpu + cloud3d-gpu` vs ESA `L2__CLOUD` & KNMI `L2__AER_LH`

![Sentinel-5P Orbit 39588 Great Lakes Spatial Render: 3-Band disamar-gpu + cloud3d-gpu vs ESA/KNMI](assets/orbit39588_disamar_cloud3d_vs_knmi.png)

---

## Highlights & Verified Benchmarks (NVIDIA RTX 2070, `sm_75`)

| Benchmark / Physics Check | Configuration | RTX 2070 GPU | CPU Baseline (Same Exact DDA) | Result / Verification |
|---|---|---|---|---|
| **GPU FP64 SASS Audit** | `cuobjdump --dump-sass bin/cloud3d-gpu` | **`0` FP64 ops** | — | 100% pure FP32 + integer DDA (no 1/32× Turing FP64 bottleneck) |
| **3D vs 1D `trace_sun_tau` Exactness** | 50,000 random 3D points, `τ = 10`, `SZA = 45°` | `14.17989` vs `14.17989` | Exact `14.17990` | **`max error = 7 × 10⁻⁶`** |
| **Homogeneous Slab Conservation** | Uniform cloud `τ = 10, g = 0.85, SZA = 45°` (`262K` phot) | `758 nm: 0.46498 vs 0.46881`<br>`760.6 nm O₂-A: 0.06905 vs 0.06935` | — | `O₂-A diff = 0.43%` (gated Russian Roulette `bounce ≥ 6, w < 0.25`) |
| **Raw-L1B GOES-19 3D Reconstruction** | `1024 × 1024 × 64` Great Lakes (`2025-06-03 18:32 UTC`), 3D parallax (`10 km → +12.4 km N`) | `7.34 s` (Python/SciPy) | Blind check vs GOES-19 L2 `CODC` & ESA `L2__CLOUD` | Blind `COD r = 0.905`; sub-km GOES `cf` vs TROPOMI `r = 0.766` (`N = 11,595`) |
| **Full `1024 × 1024` 3D Volumetric RT** | `500 m` resolution, `64 spp` = **`67.1M` 3D photons** | **`2.912 s`** (`23.04M phot/s`) | `1T: 0.080M phot/s`<br>`8T OpenMP: 0.374M phot/s` | **`278.9×` vs 1T CPU**<br>**`60.0×` vs 8T CPU** |
| **Co-Located S5P `O₂-A + O₂-B`** | All **`11,595`** TROPOMI pixels (`1024 spp × 2 [3D+1D]` = `23.7M` phot, Coupled Macro-Grid CRN) | **`1.791 s`** (`13.26M phot/s`) | — | Clear-sky noise **`std(ΔR_758) = 0.00051`** (below TROPOMI noise!) |
| **Co-Located S5P `UV 354 + 388 nm`** | All **`11,595`** TROPOMI pixels (`1024 spp × 4` = `47.5M` exact 3D Rayleigh+Cloud photons) | **`10.101 s`** (`4.70M phot/s`) | — | Captures ~3.4× UV Rayleigh shadow fill-in; `r(ΔR_388, ΔR_354) = 0.713`; exports `0.79 MB` `C3DC` v2 |

---

## Architecture: How It Beats Legacy CPU 3D RT by 263× on a 2018 GPU

1. **Two-Level L2-Resident Macro-Grid DDA (`64 × 64 × 16` = `256 KB`):**
   Each macro-voxel stores `β_maj = max(β_ext)` over a `16 × 16 × 4` fine-voxel block. Photons traverse clear sky in a single macro-step via exact integer **Amanatides–Woo 3D DDA** with synchronized `(ix, iy, iz, tmx, tmy, tmz)` empty-cell skipping, and switch to **Woodcock null-collision delta-tracking** inside cloudy macro-cells.
2. **Correlated Equivalence-Theorem Simultaneous O₂-A Path-Length RT:**
   Every scattered photon simultaneously accumulates its exact **758 nm continuum** weight AND its **760.6 nm O₂-A absorption core** weight using analytic hydrostatic Lorentz-broadened O₂ path integrals (`o2a_seg_tau`) along each 3D trajectory — capturing the real 3D photon path-length shortening/lengthening (Panel E: `ΔR_O2A / ΔR_cont = 0.41` vs `1:1`) that distorts 1D cloud/aerosol height retrievals.
3. **Coupled Plane-Parallel Macro-Grid CRN for Exact `ΔR_3D = R_3D − R_1D`:**
   In `k_render_s5p_footprints` (O₂-A + O₂-B) and `k_render_s5p_footprints_uv` (354 + 388 nm), each photon `s` marches 3D and 1D trajectories through the **identical virtual `(mx, my, mz)` macro-cell grid** using the exact same PRNG seed (exploiting plane-parallel translational invariance in 1D mode while locking medium lookups to `(ix_lock, iy_lock)`). This crushes clear-sky Monte Carlo noise to `std(ΔR_758) = 0.00051` and cuts UV Rayleigh spectral slope noise `3.3×` (`std(ΔR_354 − ΔR_388) = 0.00336`).
4. **Warp-Coherent Chunked Dispatch:**
   Splitting `64 spp` into `16` z-grid chunks of `4 spp` keeps warps tightly synchronized across heterogeneous broken-cloud vs clear-sky boundaries.

---

## Wired A/B Experiment: `cloud3d-gpu` → `disamar-gpu` on Real Sentinel-5P Orbit `39588`

To test whether real 3D cloud radiative corrections actually improve satellite retrievals (not just synthetic benchmarks), we wired `--cloud3d <file.c3dc> --cloud3d-gain <g> --cloud3d-crop <0|1>` directly into [`disamar-gpu/swath_v2`](https://github.com/suzuenhasa/disamar-gpu) (`k_apply_cloud3d_correction`, 0 FP64 ops, unaltered TROPOMI radiometric noise `se[k]` for apples-to-apples `χ²`) and ran controlled A/B tests on **real Sentinel-5P TROPOMI Orbit `39588` (`2025-06-03 18:32:53 UTC`)** co-located within **<60 seconds** of the GOES-19 `18:31:17–18:33:54 UTC` Great Lakes scan (`512 × 512 km` centered at `44.5°N, 83.0°W`).

### 1. Full 3-Band `C4-IPA` Bi-Layer AAC (`O₂-A + O₂-B + UV + --fit-cf 1 --fit-uv-ssa 1`, `N = 828` cloudy px)

| 3D Radiative Regime | `N` | Baseline 1D (`gain=0`) | Old 1-Band O₂-A Only (`gain=1`) | **All-3-Band `C3DC` v2 (`gain=1`)** |
|---|---:|---|---|---|
| **All Cloudy AAC** | `828` | `CTH MAE = 1.35 km`, `χ² = 218.8` | `1.72 km` *(+27% worse)*, `χ² = 388.9` | **`1.26 km` (`-7%` better!)**, `χ² = 288.8` |
| **3D Sunlit Cloud Walls** (`ΔR > +0.025`) | `275` | `χ² = 217.0`, `MAE = 1.26 km` | `χ² = 473.9` *(+118% worse!)* | **`χ² = 149.6` (`-31%` BETTER!!)** |
| **3D Cloud Shadows** (`ΔR < -0.025`) | `275` | `MAE = 1.45 km`, `χ² = 213.0` | `MAE = 1.02 km`, `χ² = 890.2` | **`MAE = 1.23 km` (`-15%` better)**, `χ² = 506.4` |
| **Moderate 3D** (`0.015..0.030`) | `157` | `MAE = 1.53 km` | `MAE = 1.26 km` | **`MAE = 1.29 km` (`-16%` better)** |
| **Calm 1D** (`\|ΔR\| < 0.015`) | `178` | `MAE = 1.39 km` (`r=0.546`), `χ² = 217.5` | `MAE = 1.55 km` (`r=0.455`) | **`MAE = 0.99 km` (`-29%`, `r=0.567`)**, `χ² = 220.5` |

### 2. Pure Band-6 O₂-A Broken-Cloud Bi-Layer (`N = 5,505` real TROPOMI pixels)

| 3D Radiative Regime | `N` | Baseline 1D `med χ²` | `+ cloud3d` `med χ²` | Baseline 1D `CTH MAE` (`r` vs ESA L2) | `+ cloud3d` `CTH MAE` (`r` vs ESA L2) |
|---|---:|---:|---:|---|---|
| **Calm 1D** (`\|ΔR\| < 0.015`) | `3,013` | `58.55` | `59.73` | `0.93 km` (`0.521`) | `0.97 km` (`0.521`, untouched) |
| **Strong 3D** (`\|ΔR\| > 0.030`) | `1,556` | `67.73` | `84.52` | `3.49 km` (`0.423`) | **`3.31 km` (`-5%`, `r = 0.450`)** |
| **3D Cloud Shadow** (`ΔR < -0.025`) | `685` | `70.22` | `309.53` | `3.66 km` (`0.427`) | **`2.77 km` (`-24%`, `r = 0.463`)** |
| **3D Sunlit Cloud Walls** (`ΔR > +0.025`) | `1,137` | `56.25` | **`45.28` (`-20%`)** | `3.33 km` (`0.424`) | `3.53 km` (`r = 0.430`, `g=0.5: 0.450`) |
| **All Cloudy Pixels Combined** | `5,505` | `56.90` | `61.96` | `2.10 km` (`0.515`) | **`2.03 km` (`r = 0.523`, `g=0.5: 0.531`)** |

### Honest Limitations & Remaining Scientific Challenges
- **3D Shadow Spectral `χ²` vs Height Trade-Off:** Subtracting negative `ΔR_3D` on shadowed clouds restores true cloud brightness and cuts `CTH MAE` by `15–24%` (`3.66 → 2.77 km` Band-6; `1.45 → 1.23 km` 3-band `C4-IPA`), while increasing O₂-A core `χ²` because our 2-point `(continuum, core)` equivalence-theorem interpolation is an approximation to all 127 line-by-line HITRAN channels inside the deep O₂-A band.
- **Clear-Sky Cloud-Adjacent ALH (`N = 3,130` vs KNMI `L2__AER_LH`):** All-pixel `med χ²` improves slightly (`59.74 → 58.66`) and Calm 1D stays rock-steady (`0.723 → 0.727 km`), while clear-sky ALH accuracy vs KNMI `L2__AER_LH` remains mixed (`0.765 → 0.797 km`) because KNMI is itself a **1D operational product** (not lidar ground truth) and ~60 s cloud advection + single-view cloud-base uncertainty add scatter on narrow `500 m` clear-sky shadow edges.

---

## Interactive WebGL2 3D Cloud Viewer (`web/cloud3d_viewer.html`)

Open **[`web/cloud3d_viewer.html`](web/cloud3d_viewer.html)** directly in any modern browser (Chrome, Edge, Firefox, Safari — completely self-contained `376 KB` file, zero internet or server required!).

- **Embedded Real GOES-19 Volume:** `256 × 256 × 32` real Great Lakes cloud extinction field + Lake Huron/Michigan surface albedo (`zlib`-compressed inside the HTML).
- **Draggable Split-Screen Wipe (`1D IPA ◀ | ▶ True 3D`):** Compare flat 1D Plane-Parallel column shading against true 3D volumetric ray-marched cloud shadows and sunlit cumulus walls in real time.
- **Live Sun Elevation & Azimuth Sliders:** Drag the sun low (`15°–25°`) to watch exact-km 3D shadows sweep across the Great Lakes while the 1D side stays completely blind.
- **`ΔR (3D − 1D)` Heatmap Toggle:** Visualize 3D cloud shadows (cyan/blue) vs 3D sunlit cloud walls (orange/red) directly on the 3D scene.

---

## Quick Start & Reproducible Pipeline

```bash
# 1. Build Pure-FP32 CUDA Engine (verifies 0 GPU FP64 SASS instructions)
./build.sh

# 2. Download co-located GOES-19 ABI L1B (C02 500m + C13 2km) from public NOAA AWS S3 (no auth)
#    and reconstruct parallax-corrected 1024x1024x64 3D cloud volume (.c3d):
python3 scripts/build_3d_cloud_scene.py

# 3. Run GPU 3D Volumetric Monte Carlo RT + S5P TROPOMI footprint extraction + CPU benchmark:
./bin/cloud3d-gpu \
  --scene out/goes19_orbit39588_scene.c3d \
  --img-out out/goes19_orbit39588_rt.bin \
  --s5p-out out/orbit39588_cloud3d_corr.c3dc \
  --spp 64 --spp-s5p 1024 --cpu-bench 1

# 4. Wire directly into disamar-gpu for controlled A/B experiments:
python3 scripts/eval_orbit39588_ab.py

# 5. Regenerate 6-panel comparison chart & standalone WebGL2 3D viewer:
python3 scripts/plot_cloud3d_results.py
python3 scripts/build_3d_viewer.py
```

---

## Data & License

- **Code:** MIT License.
- **Satellite Data:** Public-domain NOAA GOES-19 ABI Level-1B/L2 (`noaa-goes19.s3.amazonaws.com`) and Copernicus Sentinel-5P TROPOMI (*"Contains modified Copernicus Sentinel data [2025]"*).
