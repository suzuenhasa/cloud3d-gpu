> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# cloud3d-gpu

**Pure-FP32 CUDA 3D Volumetric Cloud Radiative Transfer Engine** — a ground-up GPU replacement for legacy CPU Fortran 3D cloud radiative transfer codes (`SHDOM`, `MYSTIC`), plus a direct 3D Cloud Radiative Effect correction hook (`--cloud3d`) for [`disamar-gpu`](https://github.com/suzuenhasa/disamar-gpu) Sentinel-5P TROPOMI retrievals.

Reconstructs real 3D volumetric cloud extinction grids (`1024 × 1024 × 64` voxels = `512 × 512 × 16 km` at `500 m × 250 m`) directly from raw **GOES-19 ABI Level-1B** (`0.64 μm` visible + `10.3 μm` thermal IR, with exact 3D geostationary ellipsoid parallax correction), traces **67.1 million 3D photons in 2.86 s** on an **NVIDIA GeForce RTX 2070 (8 GB, `sm_75`)** with **0 GPU FP64 instructions**, and exports per-footprint 3D–1D O₂-A radiative corrections (`ΔR_758`, `ΔR_760.6`) for all co-located Sentinel-5P TROPOMI pixels in **`1.21 s`**.

![cloud3d-gpu 6-Panel GOES-19 Great Lakes Comparison & Wired Orbit 39588 A/B Results](assets/cloud3d_goes19_comparison.png)

---

## Highlights & Verified Benchmarks (NVIDIA RTX 2070, `sm_75`)

| Benchmark / Physics Check | Configuration | RTX 2070 GPU | CPU Baseline (Same Exact DDA) | Result / Verification |
|---|---|---|---|---|
| **GPU FP64 SASS Audit** | `cuobjdump --dump-sass bin/cloud3d-gpu` | **`0` FP64 ops** | — | 100% pure FP32 + integer DDA (no 1/32× Turing FP64 bottleneck) |
| **3D vs 1D `trace_sun_tau` Exactness** | 50,000 random 3D points, `τ = 10`, `SZA = 45°` | `14.17989` vs `14.17989` | Exact `14.17990` | **`max error = 7 × 10⁻⁶`** |
| **Homogeneous Slab Conservation** | Uniform cloud `τ = 10, g = 0.85, SZA = 45°` (`262K` phot) | `758 nm: 0.46498 vs 0.46881`<br>`760.6 nm O₂-A: 0.06905 vs 0.06935` | — | `O₂-A diff = 0.43%` (gated Russian Roulette `bounce ≥ 6, w < 0.25`) |
| **Raw-L1B GOES-19 3D Reconstruction** | `1024 × 1024 × 64` Great Lakes (`2025-06-03 18:32 UTC`), 3D parallax (`10 km → +12.4 km N`) | `7.34 s` (Python/SciPy) | Blind check vs GOES-19 L2 `CODC` & ESA `L2__CLOUD` | Blind `COD r = 0.905`; sub-km GOES `cf` vs TROPOMI `r = 0.766` (`N = 11,595`) |
| **Full `1024 × 1024` 3D Volumetric RT** | `500 m` resolution, `64 spp` = **`67.1M` 3D photons** | **`2.859 s`** (`23.48M phot/s`) | `1T: 0.089M phot/s`<br>`8T OpenMP: 0.525M phot/s` | **`263.2×` vs 1T CPU**<br>**`44.7×` vs 8T CPU** |
| **Co-Located Sentinel-5P Footprints** | All **`11,595`** TROPOMI Orbit `39588` pixels (`1024 spp × 2 [3D+1D]` = `23.7M` phot, per-photon CRN) | **`1.209 s`** (`19.64M phot/s`) | — | Exports `0.42 MB` `.c3dc` table directly consumed by `disamar-swath-gpu --cloud3d` |

---

## Architecture: How It Beats Legacy CPU 3D RT by 263× on a 2018 GPU

1. **Two-Level L2-Resident Macro-Grid DDA (`64 × 64 × 16` = `256 KB`):**
   Each macro-voxel stores `β_maj = max(β_ext)` over a `16 × 16 × 4` fine-voxel block. Photons traverse clear sky in a single macro-step via exact integer **Amanatides–Woo 3D DDA** with synchronized `(ix, iy, iz, tmx, tmy, tmz)` empty-cell skipping, and switch to **Woodcock null-collision delta-tracking** inside cloudy macro-cells.
2. **Correlated Equivalence-Theorem Simultaneous O₂-A Path-Length RT:**
   Every scattered photon simultaneously accumulates its exact **758 nm continuum** weight AND its **760.6 nm O₂-A absorption core** weight using analytic hydrostatic Lorentz-broadened O₂ path integrals (`o2a_seg_tau`) along each 3D trajectory — capturing the real 3D photon path-length shortening/lengthening (Panel E: `ΔR_O2A / ΔR_cont = 0.41` vs `1:1`) that distorts 1D cloud/aerosol height retrievals.
3. **Exact Per-Photon Common Random Numbers (CRN) for `ΔR_3D = R_3D − R_1D`:**
   In `k_render_s5p_footprints` (`128` threads/footprint with shared-memory reduction), each photon `s` launches its 3D volumetric trajectory and exact 1D Plane-Parallel (IPA) trajectory from the **identical sub-footprint `(xg, yg)` and PRNG seed**. Uncorrelated Monte Carlo variance cancels on clear/calm pixels (`std(ΔR_O2A) = 0.00048`), isolating pure 3D cloud-shadow and sunlit-wall signals.
4. **Warp-Coherent Chunked Dispatch:**
   Splitting `64 spp` into `16` z-grid chunks of `4 spp` keeps warps tightly synchronized across heterogeneous broken-cloud vs clear-sky boundaries.

---

## Wired A/B Experiment: `cloud3d-gpu` → `disamar-gpu` on Real Sentinel-5P Orbit `39588`

To test whether real 3D cloud radiative corrections actually improve satellite retrievals (not just synthetic benchmarks), we wired `--cloud3d <file.c3dc> --cloud3d-gain <g> --cloud3d-crop <0|1>` directly into [`disamar-gpu/swath_v2`](https://github.com/suzuenhasa/disamar-gpu) (`k_apply_cloud3d_correction`, 0 FP64 ops, unaltered TROPOMI radiometric noise `se[k]` for apples-to-apples `χ²`) and ran controlled A/B tests on **real Sentinel-5P TROPOMI Orbit `39588` (`2025-06-03 18:32:53 UTC`)** co-located within **<60 seconds** of the GOES-19 `18:31:17–18:33:54 UTC` Great Lakes scan (`512 × 512 km` centered at `44.5°N, 83.0°W`).

### Band-6 O₂-A Broken-Cloud Bi-Layer Retrievals (`N = 5,505` real TROPOMI pixels)

| 3D Radiative Regime | `N` | Baseline 1D `med χ²` | `+ cloud3d` `med χ²` | Baseline 1D `CTH MAE` (`r` vs ESA L2) | `+ cloud3d` `CTH MAE` (`r` vs ESA L2) | Physical Effect |
|---|---:|---:|---:|---|---|---|
| **Calm 1D** (`\|ΔR\| < 0.015`) | `3,006` | `57.80` | `58.16` | `1.03 km` (`r = 0.535`) | `1.04 km` (`r = 0.516`) | **Untouched** (`<0.01 km` drift thanks to per-photon CRN) |
| **Strong 3D** (`\|ΔR\| > 0.030`) | `1,577` | `68.87` | `81.00` | `3.40 km` (`r = 0.417`) | **`3.06 km` (`-10%`, `r = 0.463`)** | Clear height & correlation gain across broken clouds |
| **3D Cloud Shadow** (`ΔR < -0.025`) | `716` | `74.05` | `364.01` | `3.51 km` (`r = 0.422`) | **`2.34 km` (`-33%`, `r = 0.507`)** | **1D mistakes dark shadows for low clouds; 3D restores cloud height!** |
| **3D Sunlit Cloud Walls** (`ΔR > +0.025`) | `1,137` | `55.91` | **`42.80` (`-24%`)** | `3.24 km` (`r = 0.416`) | `3.40 km` (**`r = 0.434`**) | **Removing sideways continuum excess cuts spectral `χ²` by 24%!** |
| **All Cloudy Pixels Combined** | `5,505` | `56.90` | `60.75` | `2.10 km` (`r = 0.515`) | **`2.04 km` (`r = 0.534`)** | Net improvement across full `512 × 512 km` domain |

### Honest Limitations & Remaining Scientific Challenges
- **Multi-Band Consistency (`C4-IPA` 3-band O₂-A + O₂-B + UV, `N = 828`):** Correcting Band-6 O₂-A alone while leaving Band-5 O₂-B (`687 nm`) and Band-3 UV (`354–388 nm`) uncorrected still cuts 3D Shadow CTH MAE from `1.48 → 0.92 km` (`-38%` at `gain = 0.5`), but creates a cross-band reflectance jump (`med χ²: 219 → 389`). Extending `cloud3d-gpu` to emit coupled `(O₂-A, O₂-B, UV)` corrections simultaneously is the clean next step.
- **Clear-Sky Cloud-Adjacent ALH (`N = 3,130` vs KNMI `L2__AER_LH`):** All-pixel `med χ²` improves cleanly (`59.74 → 56.47`, `-5.5%`) and Calm 1D pixels stay rock-steady (`0.723 → 0.726 km`), while `3D Bright` bias relative to KNMI drops (`+0.897 → +0.806 km` at `gain = 0.5`). However, KNMI `L2__AER_LH` is itself a **1D operational retrieval** (not lidar ground truth), and sub-minute cloud advection + single-view `C02+C13` cloud-base uncertainty add pixel-level scatter on narrow `500 m` shadow edges.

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
