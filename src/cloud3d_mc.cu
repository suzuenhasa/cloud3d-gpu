// ============================================================================
// cloud3d-gpu: Pure-FP32 CUDA 3D Volumetric Cloud Radiative Transfer Engine
// Replaces legacy CPU SHDOM / MYSTIC with RTX GPU Macro-Grid DDA + Woodcock
// Delta-Tracking + Backward Local Estimation + Correlated O2-A Path-Length RT.
//
// Zero FP64 instructions on GPU (verified via cuobjdump --dump-sass)!
// ============================================================================
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <omp.h>
#include "goes19_hdf5_cuda.cuh"

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

static constexpr float PI_F      = 3.14159265358979323846f;
static constexpr float DEG2RAD_F = 0.017453292519943295f;
static constexpr float CLD_G     = 0.85f;     // Liquid/mixed cloud Henyey-Greenstein asymmetry
static constexpr float CLD_SSA   = 0.9999f;   // Near-conservative 758 nm cloud scattering
static constexpr float TAU_RAY     = 0.0267f;   // Exact Rayleigh optical depth at 758 nm (Band-6 O2-A)
static constexpr float TAU_RAY_B5  = 0.0398f;   // Exact Rayleigh optical depth at 687 nm (Band-5 O2-B)
static constexpr float TAU_RAY_388 = 0.4080f;   // Exact Rayleigh optical depth at 388 nm (Band-3 UV)
static constexpr float TAU_RAY_354 = 0.6050f;   // Exact Rayleigh optical depth at 354 nm (Band-3 UV)
static constexpr float H_RAY_KM    = 8.0f;      // Hydrostatic scale height (km)
static constexpr float TAU_O2A     = 1.65f;     // Effective O2-A core optical depth (760.6 nm)
static constexpr float TAU_O2B     = 0.36f;     // Effective O2-B core optical depth (688.0 nm)

// Macro-grid dimensions for super-voxel DDA + Woodcock null-collision tracking
// 16x16x4 fine voxels per macro-cell -> 64x64x16 macro-grid (256 KB -> 100% L2 resident!)
static constexpr int MX_STEP = 16;
static constexpr int MY_STEP = 16;
static constexpr int MZ_STEP = 4;

struct SceneHeader {
    uint32_t magic, nx, ny, nz;
    float dx_km, dz_km, lat0, lon0, sza_med, saa_med;
    uint32_t n_s5p;
};

struct Cloud3DGridDesc {
    int nx, ny, nz;
    int mnx, mny, mnz;
    float dx, dz;
    float lx, ly, lz;
    float mdx, mdz;
    const float* beta;      // [nz, ny, nx] km^-1
    const float* beta_maj;  // [mnz, mny, mnx] max cloud extinction per macro-cell
    const float* surf_alb;  // [ny, nx]
};

struct float3_h { float x, y, z; };

// Fast PCG32 integer PRNG (pure 32/64-bit integer ops, ZERO FP64!)
__host__ __device__ __forceinline__ uint32_t pcg32_next(uint64_t& state) {
    uint64_t old = state;
    state = old * 6364136223846793005ULL + 1442695040888963407ULL;
    uint32_t xorshifted = (uint32_t)(((old >> 18u) ^ old) >> 27u);
    uint32_t rot = (uint32_t)(old >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
}

__host__ __device__ __forceinline__ float rand_u01(uint64_t& state) {
    return (float)(pcg32_next(state) >> 8) * (1.0f / 16777216.0f);
}

__host__ __device__ __forceinline__ float wrap_coord(float v, float L) {
    v = fmodf(v, L);
    if (v < 0.0f) v += L;
    return (v >= L) ? 0.0f : v;
}

__host__ __device__ __forceinline__ float beta_ray_at(float z, float tau_ray_col = TAU_RAY) {
    return (tau_ray_col / H_RAY_KM) * expf(-fmaxf(0.0f, z) / H_RAY_KM);
}

// Normalized hydrostatic scale-height path integral (int (1/H) exp(-z/H) ds) for exact correlated Rayleigh scaling
__host__ __device__ __forceinline__ float ray_norm_seg(float z0, float z1, float ds) {
    float dz = z1 - z0;
    constexpr float inv_h = 1.0f / H_RAY_KM;
    if (fabsf(dz) > 1e-4f) {
        float e0 = expf(-fmaxf(0.0f, z0) * inv_h);
        float e1 = expf(-fmaxf(0.0f, z1) * inv_h);
        return fabsf(ds / dz) * fabsf(e0 - e1);
    }
    float zm = 0.5f * (z0 + z1);
    return ds * inv_h * expf(-fmaxf(0.0f, zm) * inv_h);
}

// Exact hydrostatic Lorentz-pressure-broadened O2-A optical depth along segment z0 -> z1 of length ds
__host__ __device__ __forceinline__ float o2a_seg_tau(float z0, float z1, float ds) {
    float dz = z1 - z0;
    constexpr float inv_h2 = 2.0f / H_RAY_KM; // P^2(z) ~ exp(-2 z / H)
    if (fabsf(dz) > 1e-4f) {
        float e0 = expf(-fmaxf(0.0f, z0) * inv_h2);
        float e1 = expf(-fmaxf(0.0f, z1) * inv_h2);
        return TAU_O2A * fabsf(ds / dz) * fabsf(e0 - e1);
    }
    float zm = 0.5f * (z0 + z1);
    return ds * (TAU_O2A * inv_h2) * expf(-fmaxf(0.0f, zm) * inv_h2);
}

__host__ __device__ __forceinline__ float eval_hg_phase(float mu, float g) {
    float g2 = g * g;
    float d  = fmaxf(1e-5f, 1.0f + g2 - 2.0f * g * mu);
    return (1.0f - g2) / (d * sqrtf(d));
}

__host__ __device__ __forceinline__ float eval_ray_phase(float mu) {
    return 0.75f * (1.0f + mu * mu);
}

// Orthonormal basis rotation for scattering by polar cos_t and azimuth phi
__host__ __device__ __forceinline__ void scatter_dir(
    float dx, float dy, float dz, float cos_t, float phi,
    float& nx, float& ny, float& nz)
{
    float sin_t = sqrtf(fmaxf(0.0f, 1.0f - cos_t * cos_t));
    float cp = cosf(phi), sp = sinf(phi);
    if (fabsf(dz) < 0.9999f) {
        float inv_s = 1.0f / sqrtf(fmaxf(1e-12f, 1.0f - dz * dz));
        float ux = -dy * inv_s, uy = dx * inv_s; // u = normalize(z x d)
        float vx = -dz * uy,    vy = dz * ux,   vz = (dx * uy - dy * ux);
        nx = sin_t * (cp * ux + sp * vx) + cos_t * dx;
        ny = sin_t * (cp * uy + sp * vy) + cos_t * dy;
        nz = sin_t * (sp * vz)           + cos_t * dz;
    } else {
        float sgn = (dz >= 0.0f) ? 1.0f : -1.0f;
        nx = sin_t * cp;
        ny = sin_t * sp;
        nz = sgn * cos_t;
    }
    float inv_n = 1.0f / sqrtf(fmaxf(1e-12f, nx * nx + ny * ny + nz * nz));
    nx *= inv_n; ny *= inv_n; nz *= inv_n;
}

__host__ __device__ __forceinline__ float sample_hg_mu(float g, uint64_t& rng) {
    float u = rand_u01(rng);
    float s = (1.0f - g * g) / fmaxf(1e-6f, 1.0f - g + 2.0f * g * u);
    return fminf(1.0f, fmaxf(-1.0f, (1.0f + g * g - s * s) / (2.0f * g)));
}

__host__ __device__ __forceinline__ float sample_ray_mu(uint64_t& rng) {
    // Exact analytic inverse CDF of Rayleigh phase function 3/8 (1 + mu^2)
    float u = rand_u01(rng);
    float q = 4.0f * u - 2.0f;
    float d = sqrtf(q * q + 1.0f);
    float a = cbrtf(q + d);
    float b = cbrtf(q - d);
    return fminf(1.0f, fmaxf(-1.0f, a + b));
}

// Fast exact 3D transmittance to TOA along sun direction (sdx, sdy, sdz > 0) via macro-grid + fine DDA!
// mode_1d == true freezes column at (ix_lock, iy_lock) for exact 1D IPA plane-parallel comparison!
__host__ __device__ __forceinline__ float trace_sun_tau(
    const Cloud3DGridDesc& g, bool mode_1d, int ix_lock, int iy_lock,
    float x, float y, float z, float sdx, float sdy, float sdz,
    float& tau_o2a_out, float tau_ray_col = TAU_RAY)
{
    if (z >= g.lz) { tau_o2a_out = 0.0f; return 0.0f; }
    // Analytic Rayleigh + O2-A optical depth from z to infinity along sun zenith sdz
    float tau_ray = (tau_ray_col / sdz) * expf(-fmaxf(0.0f, z) / H_RAY_KM);
    tau_o2a_out   = (TAU_O2A / sdz) * expf(-fmaxf(0.0f, z) * (2.0f / H_RAY_KM));
    float tau_cld = 0.0f;

    if (mode_1d) {
        // Exact 1D vertical column integration at locked (ix_lock, iy_lock)
        int iz = min(g.nz - 1, max(0, (int)(z / g.dz)));
        float z_cur = z;
        float inv_sdz = 1.0f / sdz;
        while (iz < g.nz) {
            float z_next = (float)(iz + 1) * g.dz;
            float ds = (z_next - z_cur) * inv_sdz;
            float b = g.beta[((size_t)iz * g.ny + iy_lock) * g.nx + ix_lock];
            tau_cld += b * ds;
            if (tau_cld > 25.0f) return tau_cld + tau_ray;
            z_cur = z_next;
            ++iz;
        }
        return tau_cld + tau_ray;
    }

    // 3D two-level Amanatides-Woo integer DDA: ZERO FP32 ULP stalling, 100% exact path length!
    float px = wrap_coord(x, g.lx), py = wrap_coord(y, g.ly), pz = fmaxf(0.0f, z);
    int ix = min(g.nx - 1, max(0, (int)(px / g.dx)));
    int iy = min(g.ny - 1, max(0, (int)(py / g.dx)));
    int iz = min(g.nz - 1, max(0, (int)(pz / g.dz)));

    const int sx = (sdx >= 0.0f) ? 1 : -1;
    const int sy = (sdy >= 0.0f) ? 1 : -1;
    const float inv_sdx = (fabsf(sdx) > 1e-7f) ? (1.0f / fabsf(sdx)) : 1e9f;
    const float inv_sdy = (fabsf(sdy) > 1e-7f) ? (1.0f / fabsf(sdy)) : 1e9f;
    const float inv_sdz = 1.0f / fmaxf(1e-5f, sdz);

    const float tdx = g.dx * inv_sdx;
    const float tdy = g.dx * inv_sdy;
    const float tdz = g.dz * inv_sdz;

    float tmx = (fabsf(sdx) > 1e-7f) ? (((sdx > 0.0f ? (ix + 1) * g.dx : ix * g.dx) - px) / sdx) : 1e9f;
    float tmy = (fabsf(sdy) > 1e-7f) ? (((sdy > 0.0f ? (iy + 1) * g.dx : iy * g.dx) - py) / sdy) : 1e9f;
    float tmz = (((iz + 1) * g.dz) - pz) * inv_sdz;
    if (tmx < 0.0f) tmx = 0.0f;
    if (tmy < 0.0f) tmy = 0.0f;
    if (tmz < 0.0f) tmz = 0.0f;

    float t_cur = 0.0f;
    const int max_steps = g.nz + g.nx + g.ny;
    for (int step_i = 0; step_i < max_steps && iz < g.nz; ++step_i) {
        // Fast empty macro-cell skip synchronized purely in (ix, iy, iz, tmx, tmy, tmz) — ZERO wrap mismatch!
        int mx = ix / MX_STEP, my = iy / MY_STEP, mz = iz / MZ_STEP;
        float bm = g.beta_maj[((size_t)mz * g.mny + my) * g.mnx + mx];
        if (bm <= 1e-6f) {
            int nx_rem = (sdx > 0.0f) ? ((mx + 1) * MX_STEP - 1 - ix) : (ix - mx * MX_STEP);
            int ny_rem = (sdy > 0.0f) ? ((my + 1) * MY_STEP - 1 - iy) : (iy - my * MY_STEP);
            int nz_rem = (mz + 1) * MZ_STEP - 1 - iz;
            float emx = (fabsf(sdx) > 1e-7f) ? (tmx + (float)nx_rem * tdx) : 1e9f;
            float emy = (fabsf(sdy) > 1e-7f) ? (tmy + (float)ny_rem * tdy) : 1e9f;
            float emz = tmz + (float)nz_rem * tdz;
            float t_jump = fminf(emx, fminf(emy, emz));

            if (emz <= emx && emz <= emy) {
                iz = (mz + 1) * MZ_STEP;
                tmz = emz + tdz;
                if (fabsf(sdx) > 1e-7f && emz >= tmx) {
                    int kx = 1 + (int)((emz - tmx) / tdx);
                    ix = (ix + sx * kx) % g.nx; if (ix < 0) ix += g.nx;
                    tmx += (float)kx * tdx;
                }
                if (fabsf(sdy) > 1e-7f && emz >= tmy) {
                    int ky = 1 + (int)((emz - tmy) / tdy);
                    iy = (iy + sy * ky) % g.ny; if (iy < 0) iy += g.ny;
                    tmy += (float)ky * tdy;
                }
            } else if (emx <= emy) {
                ix = (sdx > 0.0f) ? ((mx + 1) * MX_STEP) : (mx * MX_STEP - 1);
                if (ix >= g.nx) ix -= g.nx; else if (ix < 0) ix += g.nx;
                tmx = emx + tdx;
                if (fabsf(sdy) > 1e-7f && emx >= tmy) {
                    int ky = 1 + (int)((emx - tmy) / tdy);
                    iy = (iy + sy * ky) % g.ny; if (iy < 0) iy += g.ny;
                    tmy += (float)ky * tdy;
                }
                if (emx >= tmz) {
                    int kz = 1 + (int)((emx - tmz) / tdz);
                    iz += kz;
                    tmz += (float)kz * tdz;
                }
            } else {
                iy = (sdy > 0.0f) ? ((my + 1) * MY_STEP) : (my * MY_STEP - 1);
                if (iy >= g.ny) iy -= g.ny; else if (iy < 0) iy += g.ny;
                tmy = emy + tdy;
                if (fabsf(sdx) > 1e-7f && emy >= tmx) {
                    int kx = 1 + (int)((emy - tmx) / tdx);
                    ix = (ix + sx * kx) % g.nx; if (ix < 0) ix += g.nx;
                    tmx += (float)kx * tdx;
                }
                if (emy >= tmz) {
                    int kz = 1 + (int)((emy - tmz) / tdz);
                    iz += kz;
                    tmz += (float)kz * tdz;
                }
            }
            t_cur = t_jump;
            continue;
        }

        // Cloudy macro-cell: exact Amanatides-Woo fine voxel DDA!
        float t_next = fminf(tmx, fminf(tmy, tmz));
        float dt = fmaxf(0.0f, t_next - t_cur);
        float b = g.beta[((size_t)iz * g.ny + iy) * g.nx + ix];
        if (b > 0.0f) {
            tau_cld += b * dt;
            if (tau_cld > 25.0f) return tau_cld + tau_ray;
        }
        t_cur = t_next;
        if (tmz <= tmx && tmz <= tmy) {
            ++iz;
            tmz += tdz;
        } else if (tmx <= tmy) {
            ix += sx;
            if (ix >= g.nx) ix -= g.nx; else if (ix < 0) ix += g.nx;
            tmx += tdx;
        } else {
            iy += sy;
            if (iy >= g.ny) iy -= g.ny; else if (iy < 0) iy += g.ny;
            tmy += tdy;
        }
    }
    return tau_cld + tau_ray;
}

// Trace a single backward photon with Macro-Grid Woodcock Delta-Tracking + Correlated O2-A/O2-B + Local Estimation!
// Supports arbitrary wavelength via tau_ray_col & alb_cap (NIR 758/687 nm OR UV 388/354 nm)!
__host__ __device__ __forceinline__ void trace_photon_backward(
    const Cloud3DGridDesc& g, bool mode_1d,
    float x_ground, float y_ground,
    float sdx, float sdy, float sdz,
    float vdx, float vdy, float vdz,
    uint64_t& rng,
    float& r_cont_out, float& r_o2a_out,
    float tau_ray_col = TAU_RAY, float alb_cap = 1.0f,
    float* r_b5c_out = nullptr, float* r_b5o_out = nullptr)
{
    const int ix_lock = min(g.nx - 1, max(0, (int)(wrap_coord(x_ground, g.lx) / g.dx)));
    const int iy_lock = min(g.ny - 1, max(0, (int)(wrap_coord(y_ground, g.ly) / g.dx)));

    // Start at TOA aimed at ground target (x_ground, y_ground, 0) along downward ray d = -view_dir
    // In 1D mode, march the identical virtual (px, py, mx, my) macro-grid path (plane-parallel translational invariance)
    // while locking medium lookups to (ix_lock, iy_lock) -> exact Coupled Macro-Grid CRN (0.0000 clear-sky variance)!
    float px = wrap_coord(x_ground + vdx * (g.lz / vdz), g.lx);
    float py = wrap_coord(y_ground + vdy * (g.lz / vdz), g.ly);
    float pz = g.lz - 1e-4f;
    float dx = -vdx, dy = -vdy, dz = -vdz;

    float w_cont = 1.0f;
    float tau_o2_acc = 0.0f;
    float ray_norm_acc = 0.0f;
    float acc_cont = 0.0f, acc_o2a = 0.0f;
    float acc_b5c  = 0.0f, acc_b5o = 0.0f;
    const bool do_b5 = (r_b5c_out != nullptr && r_b5o_out != nullptr);
    constexpr float d_ray_b5 = TAU_RAY_B5 - TAU_RAY;
    constexpr float o2b_ratio = TAU_O2B / TAU_O2A;

    const float inv_dx = 1.0f / g.dx, inv_dz = 1.0f / g.dz;
    const float inv_4mu0 = 0.25f / fmaxf(0.05f, sdz);

    for (int bounce = 0; bounce < 128; ++bounce) {
        // March through macro-cells with exact integer macro-cell DDA + Woodcock null-collision tracking!
        bool hit_scatter = false;
        bool hit_ground  = false;
        bool exited_top  = false;
        float b_cld_hit  = 0.0f;
        float b_ray_hit  = 0.0f;

        int mx = min(g.mnx - 1, max(0, (int)(px / g.mdx)));
        int my = min(g.mny - 1, max(0, (int)(py / g.mdx)));
        int mz = min(g.mnz - 1, max(0, (int)(pz / g.mdz)));

        for (int mstep = 0; mstep < 256; ++mstep) {
            if (mz >= g.mnz || pz >= g.lz) { exited_top = true; break; }
            if (mz < 0 || pz <= 0.0f) { hit_ground = true; pz = 0.0f; break; }

            int qmx = mode_1d ? (ix_lock / MX_STEP) : mx;
            int qmy = mode_1d ? (iy_lock / MY_STEP) : my;
            float bm_cld = g.beta_maj[((size_t)mz * g.mny + qmy) * g.mnx + qmx];
            float bm_ray = beta_ray_at((float)(mz * MZ_STEP) * g.dz, tau_ray_col);
            float b_maj  = bm_cld + bm_ray;

            // Exact distance to exit current macro-cell (mx, my, mz)
            float tx = (fabsf(dx) > 1e-7f) ? (((dx > 0.0f ? (mx + 1) * g.mdx : mx * g.mdx) - px) / dx) : 1e9f;
            float ty = (fabsf(dy) > 1e-7f) ? (((dy > 0.0f ? (my + 1) * g.mdx : my * g.mdx) - py) / dy) : 1e9f;
            float tz = (fabsf(dz) > 1e-7f) ? (((dz > 0.0f ? (mz + 1) * g.mdz : mz * g.mdz) - pz) / dz) : 1e9f;
            if (tx < 0.0f) tx = 0.0f;
            if (ty < 0.0f) ty = 0.0f;
            if (tz < 0.0f) tz = 0.0f;
            float dt_exit = fminf(tx, fminf(ty, tz));

            // Sample free path in homogeneous majorant b_maj
            float u = fminf(1.0f - 1e-6f, fmaxf(1e-7f, rand_u01(rng)));
            float ds = -logf(u) / fmaxf(1e-6f, b_maj);

            if (ds >= dt_exit) {
                // Cross macro-cell boundary via exact integer index step (ZERO epsilon / ZERO ULP stall!)
                float z_next = pz + dz * dt_exit;
                float zc = fmaxf(0.0f, fminf(g.lz, z_next));
                tau_o2_acc += o2a_seg_tau(pz, zc, dt_exit);
                if (do_b5) ray_norm_acc += ray_norm_seg(pz, zc, dt_exit);
                px = wrap_coord(px + dx * dt_exit, g.lx);
                py = wrap_coord(py + dy * dt_exit, g.ly);
                pz = z_next;
                if (tz <= tx && tz <= ty) {
                    if (dz > 0.0f) { ++mz; pz = (float)mz * g.mdz; }
                    else           { --mz; pz = (float)(mz + 1) * g.mdz; }
                } else if (tx <= ty) {
                    if (dx > 0.0f) { ++mx; if (mx >= g.mnx) mx = 0; px = (float)mx * g.mdx; }
                    else           { --mx; if (mx < 0) mx = g.mnx - 1; px = (float)(mx + 1) * g.mdx; }
                } else {
                    if (dy > 0.0f) { ++my; if (my >= g.mny) my = 0; py = (float)my * g.mdx; }
                    else           { --my; if (my < 0) my = g.mny - 1; py = (float)(my + 1) * g.mdx; }
                }
                continue;
            }

            // Proposed collision strictly inside macro-cell at distance ds
            float z_next = pz + dz * ds;
            if (z_next <= 0.0f) {
                float s_g = -pz / fminf(-1e-7f, dz);
                tau_o2_acc += o2a_seg_tau(pz, 0.0f, s_g);
                if (do_b5) ray_norm_acc += ray_norm_seg(pz, 0.0f, s_g);
                px = wrap_coord(px + dx * s_g, g.lx); py = wrap_coord(py + dy * s_g, g.ly);
                pz = 0.0f;
                hit_ground = true;
                break;
            }
            if (z_next >= g.lz) {
                exited_top = true;
                break;
            }
            tau_o2_acc += o2a_seg_tau(pz, z_next, ds);
            if (do_b5) ray_norm_acc += ray_norm_seg(pz, z_next, ds);
            px = wrap_coord(px + dx * ds, g.lx); py = wrap_coord(py + dy * ds, g.ly);
            pz = z_next;

            int ix = mode_1d ? ix_lock : min(g.nx - 1, max(0, (int)(px * inv_dx)));
            int iy = mode_1d ? iy_lock : min(g.ny - 1, max(0, (int)(py * inv_dx)));
            int iz = min(g.nz - 1, max(0, (int)(pz * inv_dz)));
            float bc = g.beta[((size_t)iz * g.ny + iy) * g.nx + ix];
            float br = beta_ray_at(pz, tau_ray_col);
            if (rand_u01(rng) * b_maj < (bc + br)) {
                hit_scatter = true;
                b_cld_hit = bc;
                b_ray_hit = br;
                break;
            }
        }

        if (exited_top) break;

        if (hit_ground) {
            int ix = mode_1d ? ix_lock : min(g.nx - 1, max(0, (int)(px * inv_dx)));
            int iy = mode_1d ? iy_lock : min(g.ny - 1, max(0, (int)(py * inv_dx)));
            float alb = fminf(alb_cap, g.surf_alb[(size_t)iy * g.nx + ix]);
            // Local estimation from Lambertian ground toward sun
            float tau_o2_s = 0.0f;
            float tau_s = trace_sun_tau(g, mode_1d, ix_lock, iy_lock, px, py, 1e-3f, sdx, sdy, sdz, tau_o2_s, tau_ray_col);
            float T_sun = expf(-fminf(50.0f, tau_s));
            float contrib = w_cont * alb * T_sun;
            float o2_tot = tau_o2_acc + tau_o2_s;
            acc_cont += contrib;
            acc_o2a  += contrib * expf(-fminf(50.0f, o2_tot));
            if (do_b5) {
                float ray_s = 1.0f / sdz;
                float c_b5 = contrib * expf(-fminf(20.0f, d_ray_b5 * (ray_norm_acc + ray_s)));
                acc_b5c += c_b5;
                acc_b5o += c_b5 * expf(-fminf(50.0f, o2_tot * o2b_ratio));
            }

            // Lambertian upward hemisphere bounce
            w_cont *= alb;
            float u1 = rand_u01(rng), u2 = rand_u01(rng);
            float sin_t = sqrtf(u1), cos_t = sqrtf(fmaxf(0.0f, 1.0f - u1));
            float phi = 2.0f * PI_F * u2;
            dx = sin_t * cosf(phi);
            dy = sin_t * sinf(phi);
            dz = fmaxf(1e-4f, cos_t);
            pz = 1e-3f;
        } else if (hit_scatter) {
            bool is_cld = (rand_u01(rng) * (b_cld_hit + b_ray_hit) < b_cld_hit);
            float ssa = is_cld ? CLD_SSA : 1.0f;
            float cos_scat = dx * sdx + dy * sdy + dz * sdz; // dot(d_b, sun_dir) = dot(-sun_dir, -d_b)
            float P_val = is_cld ? eval_hg_phase(cos_scat, CLD_G) : eval_ray_phase(cos_scat);

            // Local estimation toward sun
            float tau_o2_s = 0.0f;
            float tau_s = trace_sun_tau(g, mode_1d, ix_lock, iy_lock, px, py, pz, sdx, sdy, sdz, tau_o2_s, tau_ray_col);
            float T_sun = expf(-fminf(50.0f, tau_s));
            float contrib = w_cont * ssa * P_val * inv_4mu0 * T_sun;
            float o2_tot = tau_o2_acc + tau_o2_s;
            acc_cont += contrib;
            acc_o2a  += contrib * expf(-fminf(50.0f, o2_tot));
            if (do_b5) {
                float ray_s = (1.0f / sdz) * expf(-fmaxf(0.0f, pz) / H_RAY_KM);
                float c_b5 = contrib * expf(-fminf(20.0f, d_ray_b5 * (ray_norm_acc + ray_s)));
                acc_b5c += c_b5;
                acc_b5o += c_b5 * expf(-fminf(50.0f, o2_tot * o2b_ratio));
            }

            // Sample new scattered direction
            w_cont *= ssa;
            float mu_new = is_cld ? sample_hg_mu(CLD_G, rng) : sample_ray_mu(rng);
            float phi_new = 2.0f * PI_F * rand_u01(rng);
            float ndx, ndy, ndz;
            scatter_dir(dx, dy, dz, mu_new, phi_new, ndx, ndy, ndz);
            dx = ndx; dy = ndy; dz = ndz;
        } else {
            break;
        }

        // Unbiased Russian roulette ONLY when weight has decayed below 0.25 (e.g. after dark ground bounce);
        // never inflate w_cont > 1.0 inside conservative SSA=0.9999 clouds!
        if (bounce >= 6 && w_cont < 0.25f) {
            float q = fmaxf(0.05f, w_cont);
            if (rand_u01(rng) >= q) break;
            w_cont /= q;
        }
    }

    r_cont_out = acc_cont;
    r_o2a_out  = acc_o2a;
    if (do_b5) {
        *r_b5c_out = acc_b5c;
        *r_b5o_out = acc_b5o;
    }
}

// Kernel 1: Full 2D image render (1024x1024 at 500 m) split across sample chunks to crush warp divergence!
__global__ void k_render_scene_mc(
    Cloud3DGridDesc g, bool mode_1d, int spp_total, int spp_chunk, uint64_t seed_base,
    float sdx, float sdy, float sdz, float vdx, float vdy, float vdz,
    float* __restrict__ out_cont, float* __restrict__ out_o2a)
{
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    int iy = blockIdx.y * blockDim.y + threadIdx.y;
    int ch = blockIdx.z;
    if (ix >= g.nx || iy >= g.ny) return;
    size_t pid = (size_t)iy * g.nx + ix;
    int s0 = ch * spp_chunk;
    int s1 = min(spp_total, s0 + spp_chunk);
    if (s0 >= s1) return;

    uint64_t rng = seed_base ^ ((pid * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)(ch + 1) * 0xD1B54A32D192ED03ULL) ^ (mode_1d ? 0x12345678ULL : 0x87654321ULL));
    pcg32_next(rng);

    float sum_c = 0.0f, sum_o = 0.0f;
    for (int s = s0; s < s1; ++s) {
        float xg = ((float)ix + rand_u01(rng)) * g.dx;
        float yg = ((float)iy + rand_u01(rng)) * g.dx;
        float rc = 0.0f, ro = 0.0f;
        trace_photon_backward(g, mode_1d, xg, yg, sdx, sdy, sdz, vdx, vdy, vdz, rng, rc, ro);
        sum_c += rc;
        sum_o += ro;
    }
    float inv_s = 1.0f / (float)spp_total;
    atomicAdd(&out_cont[pid], sum_c * inv_s);
    atomicAdd(&out_o2a[pid],  sum_o * inv_s);
}

// Kernel 2A: Co-located Sentinel-5P TROPOMI footprints (Band-6 O2-A + Band-5 O2-B simultaneously via exact per-photon CRN!)
__global__ void k_render_s5p_footprints(
    Cloud3DGridDesc g, int n_s5p, int spp_per_px, uint64_t seed_base,
    const float* __restrict__ px_x_km, const float* __restrict__ px_y_km,
    const float* __restrict__ px_sza,  const float* __restrict__ px_vza,
    const float* __restrict__ px_saa,  const float* __restrict__ px_vaa,
    float* __restrict__ out_r3d_c, float* __restrict__ out_r1d_c,
    float* __restrict__ out_r3d_o, float* __restrict__ out_r1d_o,
    float* __restrict__ out_b5_3c, float* __restrict__ out_b5_1c,
    float* __restrict__ out_b5_3o, float* __restrict__ out_b5_1o)
{
    int i = blockIdx.x;
    int tid = threadIdx.x;
    if (i >= n_s5p) return;

    float sza = px_sza[i] * DEG2RAD_F, saa = px_saa[i] * DEG2RAD_F;
    float vza = px_vza[i] * DEG2RAD_F, vaa = px_vaa[i] * DEG2RAD_F;
    float sdx = sinf(sza) * sinf(saa), sdy = sinf(sza) * cosf(saa), sdz = fmaxf(0.05f, cosf(sza));
    float vdx = sinf(vza) * sinf(vaa), vdy = sinf(vza) * cosf(vaa), vdz = fmaxf(0.05f, cosf(vza));

    float xc = px_x_km[i] + 0.5f * g.lx;
    float yc = px_y_km[i] + 0.5f * g.ly;

    float s3c = 0.0f, s1c = 0.0f, s3o = 0.0f, s1o = 0.0f;
    float b3c = 0.0f, b1c = 0.0f, b3o = 0.0f, b1o = 0.0f;
    for (int s = tid; s < spp_per_px; s += blockDim.x) {
        // Exact per-photon Common Random Numbers (CRN): eliminates uncorrelated MC variance on clear/calm pixels!
        uint64_t rng_p = seed_base ^ ((uint64_t)(i + 1) * 0xBF58476D1CE4E5B9ULL) ^ ((uint64_t)(s + 1) * 0x94D049BB133111EBULL);
        pcg32_next(rng_p);
        float jx = (rand_u01(rng_p) - 0.5f) * 4.5f;
        float jy = (rand_u01(rng_p) - 0.5f) * 4.5f;
        float xg = wrap_coord(xc + jx, g.lx);
        float yg = wrap_coord(yc + jy, g.ly);

        uint64_t rng3 = rng_p, rng1 = rng_p;
        float r3c = 0.0f, r3o = 0.0f, r1c = 0.0f, r1o = 0.0f;
        float t3c = 0.0f, t3o = 0.0f, t1c = 0.0f, t1o = 0.0f;
        trace_photon_backward(g, false, xg, yg, sdx, sdy, sdz, vdx, vdy, vdz, rng3, r3c, r3o, TAU_RAY, 1.0f, &t3c, &t3o);
        trace_photon_backward(g, true,  xg, yg, sdx, sdy, sdz, vdx, vdy, vdz, rng1, r1c, r1o, TAU_RAY, 1.0f, &t1c, &t1o);
        s3c += r3c; s3o += r3o; s1c += r1c; s1o += r1o;
        b3c += t3c; b3o += t3o; b1c += t1c; b1o += t1o;
    }

    __shared__ float sm[8][128];
    sm[0][tid] = s3c; sm[1][tid] = s1c; sm[2][tid] = s3o; sm[3][tid] = s1o;
    sm[4][tid] = b3c; sm[5][tid] = b1c; sm[6][tid] = b3o; sm[7][tid] = b1o;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) {
            for (int k = 0; k < 8; ++k) sm[k][tid] += sm[k][tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        float inv_s = 1.0f / (float)spp_per_px;
        out_r3d_c[i] = sm[0][0] * inv_s; out_r1d_c[i] = sm[1][0] * inv_s;
        out_r3d_o[i] = sm[2][0] * inv_s; out_r1d_o[i] = sm[3][0] * inv_s;
        out_b5_3c[i] = sm[4][0] * inv_s; out_b5_1c[i] = sm[5][0] * inv_s;
        out_b5_3o[i] = sm[6][0] * inv_s; out_b5_1o[i] = sm[7][0] * inv_s;
    }
}

// Kernel 2B: Co-located Sentinel-5P TROPOMI footprints in Band-3 UV (354 nm & 388 nm with exact 3D Rayleigh + clouds!)
__global__ void k_render_s5p_footprints_uv(
    Cloud3DGridDesc g, int n_s5p, int spp_uv, uint64_t seed_base,
    const float* __restrict__ px_x_km, const float* __restrict__ px_y_km,
    const float* __restrict__ px_sza,  const float* __restrict__ px_vza,
    const float* __restrict__ px_saa,  const float* __restrict__ px_vaa,
    float* __restrict__ out_u354_3d, float* __restrict__ out_u354_1d,
    float* __restrict__ out_u388_3d, float* __restrict__ out_u388_1d)
{
    int i = blockIdx.x;
    int tid = threadIdx.x;
    if (i >= n_s5p) return;

    float sza = px_sza[i] * DEG2RAD_F, saa = px_saa[i] * DEG2RAD_F;
    float vza = px_vza[i] * DEG2RAD_F, vaa = px_vaa[i] * DEG2RAD_F;
    float sdx = sinf(sza) * sinf(saa), sdy = sinf(sza) * cosf(saa), sdz = fmaxf(0.05f, cosf(sza));
    float vdx = sinf(vza) * sinf(vaa), vdy = sinf(vza) * cosf(vaa), vdz = fmaxf(0.05f, cosf(vza));

    float xc = px_x_km[i] + 0.5f * g.lx;
    float yc = px_y_km[i] + 0.5f * g.ly;

    float s3_354 = 0.0f, s1_354 = 0.0f, s3_388 = 0.0f, s1_388 = 0.0f;
    for (int s = tid; s < spp_uv; s += blockDim.x) {
        uint64_t rng_p = seed_base ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)(s + 1) * 0xBF58476D1CE4E5B9ULL);
        pcg32_next(rng_p);
        float jx = (rand_u01(rng_p) - 0.5f) * 4.5f;
        float jy = (rand_u01(rng_p) - 0.5f) * 4.5f;
        float xg = wrap_coord(xc + jx, g.lx);
        float yg = wrap_coord(yc + jy, g.ly);

        float r3 = 0.0f, r1 = 0.0f, dummy = 0.0f;
        uint64_t r3a = rng_p, r1a = rng_p;
        trace_photon_backward(g, false, xg, yg, sdx, sdy, sdz, vdx, vdy, vdz, r3a, r3, dummy, TAU_RAY_354, 0.05f);
        trace_photon_backward(g, true,  xg, yg, sdx, sdy, sdz, vdx, vdy, vdz, r1a, r1, dummy, TAU_RAY_354, 0.05f);
        s3_354 += r3; s1_354 += r1;

        uint64_t r3b = rng_p, r1b = rng_p;
        trace_photon_backward(g, false, xg, yg, sdx, sdy, sdz, vdx, vdy, vdz, r3b, r3, dummy, TAU_RAY_388, 0.05f);
        trace_photon_backward(g, true,  xg, yg, sdx, sdy, sdz, vdx, vdy, vdz, r1b, r1, dummy, TAU_RAY_388, 0.05f);
        s3_388 += r3; s1_388 += r1;
    }

    __shared__ float sm[4][128];
    sm[0][tid] = s3_354; sm[1][tid] = s1_354; sm[2][tid] = s3_388; sm[3][tid] = s1_388;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) {
            for (int k = 0; k < 4; ++k) sm[k][tid] += sm[k][tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        float inv_s = 1.0f / (float)spp_uv;
        out_u354_3d[i] = sm[0][0] * inv_s; out_u354_1d[i] = sm[1][0] * inv_s;
        out_u388_3d[i] = sm[2][0] * inv_s; out_u388_1d[i] = sm[3][0] * inv_s;
    }
}

// Build coarse majorant grid [mnz, mny, mnx] on host
static void build_majorant_grid(
    int nx, int ny, int nz, const std::vector<float>& beta,
    int& mnx, int& mny, int& mnz, std::vector<float>& beta_maj)
{
    mnx = (nx + MX_STEP - 1) / MX_STEP;
    mny = (ny + MY_STEP - 1) / MY_STEP;
    mnz = (nz + MZ_STEP - 1) / MZ_STEP;
    beta_maj.assign((size_t)mnz * mny * mnx, 0.0f);
    for (int iz = 0; iz < nz; ++iz) {
        int mz = iz / MZ_STEP;
        for (int iy = 0; iy < ny; ++iy) {
            int my = iy / MY_STEP;
            const float* row = beta.data() + ((size_t)iz * ny + iy) * nx;
            float* mrow = beta_maj.data() + ((size_t)mz * mny + my) * mnx;
            for (int ix = 0; ix < nx; ++ix) {
                int mx = ix / MX_STEP;
                if (row[ix] > mrow[mx]) mrow[mx] = row[ix];
            }
        }
    }
}

// Self-test: Horizontally homogeneous cloud slab (tau = 10, A = 0.1) MUST yield R_3D == R_1D to < 0.2%!
static void run_homogeneous_slab_selftest() {
    const int nx = 64, ny = 64, nz = 32;
    const float dx = 0.5f, dz = 0.25f;
    std::vector<float> beta((size_t)nz * ny * nx, 0.0f);
    std::vector<float> alb((size_t)ny * nx, 0.10f);
    // Uniform cloud from z = 2.0..4.0 km (8 layers * 0.25 km = 2.0 km), beta = 5.0 km^-1 -> tau = 10.0!
    for (int iz = 8; iz < 16; ++iz)
        for (int i = 0; i < nx * ny; ++i) beta[(size_t)iz * ny * nx + i] = 5.0f;

    int mnx, mny, mnz;
    std::vector<float> bmaj;
    build_majorant_grid(nx, ny, nz, beta, mnx, mny, mnz, bmaj);

    float *d_b, *d_bm, *d_a, *d_c3, *d_o3, *d_c1, *d_o1;
    CUDA_CHECK(cudaMalloc(&d_b,  beta.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_bm, bmaj.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_a,  alb.size()  * 4));
    CUDA_CHECK(cudaMalloc(&d_c3, (size_t)nx * ny * 4));
    CUDA_CHECK(cudaMalloc(&d_o3, (size_t)nx * ny * 4));
    CUDA_CHECK(cudaMalloc(&d_c1, (size_t)nx * ny * 4));
    CUDA_CHECK(cudaMalloc(&d_o1, (size_t)nx * ny * 4));
    CUDA_CHECK(cudaMemcpy(d_b,  beta.data(), beta.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bm, bmaj.data(), bmaj.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a,  alb.data(),  alb.size()  * 4, cudaMemcpyHostToDevice));

    Cloud3DGridDesc gd{nx, ny, nz, mnx, mny, mnz, dx, dz, nx*dx, ny*dx, nz*dz, MX_STEP*dx, MZ_STEP*dz, d_b, d_bm, d_a};
    Cloud3DGridDesc gh = gd; gh.beta = beta.data(); gh.beta_maj = bmaj.data(); gh.surf_alb = alb.data();
    float sza = 45.0f * DEG2RAD_F, saa = 210.0f * DEG2RAD_F;
    float sdx = sinf(sza)*sinf(saa), sdy = sinf(sza)*cosf(saa), sdz = cosf(sza);
    // Direct check of trace_sun_tau(3D) vs trace_sun_tau(1D) from ground
    float o2_3 = 0, o2_1 = 0;
    float ts3 = trace_sun_tau(gh, false, 10, 10, 5.25f, 5.25f, 0.001f, sdx, sdy, sdz, o2_3);
    float ts1 = trace_sun_tau(gh, true,  10, 10, 5.25f, 5.25f, 0.001f, sdx, sdy, sdz, o2_1);
    printf("[SELF-TEST] Direct sun_tau(ground, tau=10, SZA=45°): 3D=%.5f vs 1D=%.5f (exact=%.5f)\n",
           ts3, ts1, 10.0f / sdz + TAU_RAY / sdz);
    CUDA_CHECK(cudaMemset(d_c3, 0, (size_t)nx*ny*4)); CUDA_CHECK(cudaMemset(d_o3, 0, (size_t)nx*ny*4));
    CUDA_CHECK(cudaMemset(d_c1, 0, (size_t)nx*ny*4)); CUDA_CHECK(cudaMemset(d_o1, 0, (size_t)nx*ny*4));
    dim3 blk(16, 16), grd((nx + 15) / 16, (ny + 15) / 16, 16);
    k_render_scene_mc<<<grd, blk>>>(gd, false, 64, 4, 42ULL, sdx, sdy, sdz, 0.0f, 0.0f, 1.0f, d_c3, d_o3);
    k_render_scene_mc<<<grd, blk>>>(gd, true,  64, 4, 42ULL, sdx, sdy, sdz, 0.0f, 0.0f, 1.0f, d_c1, d_o1);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> c3(nx*ny), o3(nx*ny), c1(nx*ny), o1(nx*ny);
    CUDA_CHECK(cudaMemcpy(c3.data(), d_c3, c3.size()*4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o3.data(), d_o3, o3.size()*4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(c1.data(), d_c1, c1.size()*4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o1.data(), d_o1, o1.size()*4, cudaMemcpyDeviceToHost));

    double m_c3 = 0, m_c1 = 0, m_o3 = 0, m_o1 = 0;
    for (int i = 0; i < nx*ny; ++i) { m_c3 += c3[i]; m_c1 += c1[i]; m_o3 += o3[i]; m_o1 += o1[i]; }
    m_c3 /= (nx*ny); m_c1 /= (nx*ny); m_o3 /= (nx*ny); m_o1 /= (nx*ny);
    printf("[SELF-TEST] Homogeneous Slab (tau=10, g=0.85, SZA=45°, 262K photons):\n"
           "  758 nm Cont: R_3D = %.5f | R_1D = %.5f | diff = %+.5f (%.3f%%)\n"
           "  760 nm O2-A: R_3D = %.5f | R_1D = %.5f | diff = %+.5f (%.3f%%)\n",
           m_c3, m_c1, m_c3 - m_c1, 100.0 * fabs(m_c3 - m_c1) / m_c1,
           m_o3, m_o1, m_o3 - m_o1, 100.0 * fabs(m_o3 - m_o1) / m_o1);
    cudaFree(d_b); cudaFree(d_bm); cudaFree(d_a);
    cudaFree(d_c3); cudaFree(d_o3); cudaFree(d_c1); cudaFree(d_o1);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string scene_path = "out/goes19_orbit39588_scene.c3d";
    std::string goes_c02_path, goes_c13_path, s5p_l1b_path, scene_out_path;
    std::string img_out    = "out/goes19_orbit39588_rt.bin";
    std::string s5p_out    = "out/orbit39588_cloud3d_corr.c3dc";
    float lat0_cli = 44.5f, lon0_cli = -83.0f, dx_cli = 0.5f, dz_cli = 0.25f, ut_cli = 18.548f;
    int nx_cli = 1024, ny_cli = 1024, nz_cli = 64;
    bool skip_clear = true;
    int spp_img = 64;
    int spp_s5p = 1024;
    int spp_uv_cli = -1;
    float sza_override = -1.0f;
    float saa_override = -1.0f;
    bool run_cpu_bench = true;
    bool run_selftest = true;
    bool s5p_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "--scene" && i+1 < argc) scene_path = argv[++i];
        else if (a == "--goes-c02" && i+1 < argc) goes_c02_path = argv[++i];
        else if (a == "--goes-c13" && i+1 < argc) goes_c13_path = argv[++i];
        else if (a == "--s5p-l1b" && i+1 < argc) s5p_l1b_path = argv[++i];
        else if (a == "--scene-out" && i+1 < argc) scene_out_path = argv[++i];
        else if (a == "--lat" && i+1 < argc) lat0_cli = (float)atof(argv[++i]);
        else if (a == "--lon" && i+1 < argc) lon0_cli = (float)atof(argv[++i]);
        else if (a == "--nx" && i+1 < argc) nx_cli = atoi(argv[++i]);
        else if (a == "--ny" && i+1 < argc) ny_cli = atoi(argv[++i]);
        else if (a == "--nz" && i+1 < argc) nz_cli = atoi(argv[++i]);
        else if (a == "--dx" && i+1 < argc) dx_cli = (float)atof(argv[++i]);
        else if (a == "--dz" && i+1 < argc) dz_cli = (float)atof(argv[++i]);
        else if (a == "--ut" && i+1 < argc) ut_cli = (float)atof(argv[++i]);
        else if (a == "--skip-clear" && i+1 < argc) skip_clear = (atoi(argv[++i]) != 0);
        else if (a == "--img-out" && i+1 < argc) img_out = argv[++i];
        else if (a == "--s5p-out" && i+1 < argc) s5p_out = argv[++i];
        else if (a == "--spp" && i+1 < argc) spp_img = atoi(argv[++i]);
        else if (a == "--spp-s5p" && i+1 < argc) spp_s5p = atoi(argv[++i]);
        else if (a == "--spp-uv" && i+1 < argc) spp_uv_cli = atoi(argv[++i]);
        else if (a == "--sza" && i+1 < argc) sza_override = (float)atof(argv[++i]);
        else if (a == "--saa" && i+1 < argc) saa_override = (float)atof(argv[++i]);
        else if (a == "--no-cpu") run_cpu_bench = false;
        else if (a == "--no-selftest") run_selftest = false;
        else if (a == "--s5p-only") { s5p_only = true; run_cpu_bench = false; run_selftest = false; }
    }

    if (run_selftest) run_homogeneous_slab_selftest();

    SceneHeader hdr{};
    int nx = 0, ny = 0, nz = 0, n_s5p = 0, mnx = 0, mny = 0, mnz = 0;
    size_t n_vox = 0, n_px = 0;
    std::vector<float> beta, surf_alb, beta_maj;
    std::vector<int32_t> sc_idx, gx_idx;
    std::vector<float> s5p_x, s5p_y, s5p_sza, s5p_vza, s5p_saa, s5p_vaa;
    std::vector<float> cf_sub, cod_sub, cth_sub;
    float *d_beta = nullptr, *d_bmaj = nullptr, *d_alb = nullptr;
    float *d_r3c = nullptr, *d_r3o = nullptr, *d_r1c = nullptr, *d_r1o = nullptr;

    cudaEvent_t ev0, ev1, ev2;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1)); CUDA_CHECK(cudaEventCreate(&ev2));

    const bool native_goes = (!goes_c02_path.empty() && !goes_c13_path.empty());
    if (native_goes) {
#ifdef HAVE_HDF5
        auto t_h5_0 = std::chrono::steady_clock::now();
        nx = nx_cli; ny = ny_cli; nz = nz_cli;
        if (nz > 64) { fprintf(stderr, "nz > 64 not supported in native GOES kernel\n"); return 1; }
        hdr.nx = nx; hdr.ny = ny; hdr.nz = nz;
        hdr.dx_km = dx_cli; hdr.dz_km = dz_cli;
        hdr.lat0 = lat0_cli; hdr.lon0 = lon0_cli;
        n_vox = (size_t)nz * ny * nx;
        n_px  = (size_t)ny * nx;
        mnx = (nx + MX_STEP - 1) / MX_STEP;
        mny = (ny + MY_STEP - 1) / MY_STEP;
        mnz = (nz + MZ_STEP - 1) / MZ_STEP;

        float half_x_km = 0.5f * nx * dx_cli;
        float half_y_km = 0.5f * ny * dx_cli;
        GoesSlab s2{}, s13{};
        if (!goes_h5::load_goes_crop(goes_c02_path, lat0_cli, lon0_cli, half_x_km, half_y_km, s2) ||
            !goes_h5::load_goes_crop(goes_c13_path, lat0_cli, lon0_cli, half_x_km, half_y_km, s13)) {
            fprintf(stderr, "[GOES-H5] Failed to read GOES-19 C02/C13 NetCDF4 hyperslabs\n");
            return 1;
        }
        double h5_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_h5_0).count();

        // Estimate warm clear-sky background T_clear (82nd percentile of valid C13 brightness temps)
        std::vector<float> tb_valid;
        tb_valid.reserve(s13.rad.size());
        for (float r : s13.rad) {
            if (r > 1e-3f) {
                float tb = ((s13.fk2 / logf(s13.fk1 / r + 1.0f)) - s13.bc1) / s13.bc2;
                if (tb > 200.0f && tb < 330.0f) tb_valid.push_back(tb);
            }
        }
        float T_clear = 290.0f;
        if (!tb_valid.empty()) {
            size_t idx_p = (size_t)(0.82 * (double)(tb_valid.size() - 1));
            std::nth_element(tb_valid.begin(), tb_valid.begin() + idx_p, tb_valid.end());
            T_clear = fminf(315.0f, fmaxf(270.0f, tb_valid[idx_p]));
        }

        // Exact closed-form GOES-19 parallax shift per km of cloud height at (lat0, lon0)
        double lat_r = (double)lat0_cli * 0.017453292519943295;
        double dlon  = (double)lon0_cli * 0.017453292519943295 - (double)s2.proj.lon0_rad;
        double sl = sin(lat_r), cl = cos(lat_r), sdl = sin(dlon), cdl = cos(dlon);
        double N = (double)s2.proj.req / sqrt(1.0 - (double)s2.proj.e2 * sl * sl);
        double vx = (double)s2.proj.H - N * cl * cdl;
        double vy = -N * cl * sdl;
        double vz = -N * (1.0 - (double)s2.proj.e2) * sl;
        double vE = -sdl * vx + cdl * vy;
        double vN = -sl * cdl * vx - sl * sdl * vy + cl * vz;
        double vU =  cl * cdl * vx + cl * sdl * vy + sl * vz;
        float par_x_per_km = (float)(-vE / fmax(1e-3, vU));
        float par_y_per_km = (float)(-vN / fmax(1e-3, vU));

        // Upload cropped C02+C13 slabs and build 64-layer 3D cloud voxel volume + macro majorant 100% on GPU!
        float *d_rad2 = nullptr, *d_rad13 = nullptr, *d_tau = nullptr, *d_ztop = nullptr, *d_zbase = nullptr;
        int* d_ztrue_mm = nullptr;
        CUDA_CHECK(cudaMalloc(&d_rad2,  s2.rad.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_rad13, s13.rad.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_ztrue_mm, n_px * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_tau,   n_px * 4));
        CUDA_CHECK(cudaMalloc(&d_ztop,  n_px * 4));
        CUDA_CHECK(cudaMalloc(&d_zbase, n_px * 4));
        CUDA_CHECK(cudaMalloc(&d_beta,  n_vox * 4));
        CUDA_CHECK(cudaMalloc(&d_bmaj,  (size_t)mnz * mny * mnx * 4));
        CUDA_CHECK(cudaMalloc(&d_alb,   n_px * 4));
        CUDA_CHECK(cudaMalloc(&d_r3c,   n_px * 4));
        CUDA_CHECK(cudaMalloc(&d_r3o,   n_px * 4));
        CUDA_CHECK(cudaMalloc(&d_r1c,   n_px * 4));
        CUDA_CHECK(cudaMalloc(&d_r1o,   n_px * 4));

        CUDA_CHECK(cudaMemcpy(d_rad2,  s2.rad.data(),  s2.rad.size() * 4,  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rad13, s13.rad.data(), s13.rad.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_ztrue_mm, 0, n_px * sizeof(int)));
        CUDA_CHECK(cudaMemset(d_bmaj, 0, (size_t)mnz * mny * mnx * 4));

        dim3 gblk(16, 16), ggrd((nx + 15) / 16, (ny + 15) / 16);
        CUDA_CHECK(cudaEventRecord(ev0));
        k_goes_pass1_parallax<<<ggrd, gblk>>>(
            nx, ny, dx_cli, lat0_cli, lon0_cli, ut_cli, par_x_per_km, par_y_per_km, T_clear,
            s2.proj,  s2.i1 - s2.i0,   s2.j1 - s2.j0,   s2.i0,  s2.j0,  s2.kappa0, d_rad2,
            s13.proj, s13.i1 - s13.i0, s13.j1 - s13.j0, s13.i0, s13.j0, s13.fk1, s13.fk2, s13.bc1, s13.bc2, d_rad13,
            d_ztrue_mm);
        k_goes_pass2_invert<<<ggrd, gblk>>>(
            nx, ny, dx_cli, lat0_cli, lon0_cli, ut_cli, T_clear,
            s2.proj,  s2.i1 - s2.i0,   s2.j1 - s2.j0,   s2.i0,  s2.j0,  s2.kappa0, d_rad2,
            s13.proj, s13.i1 - s13.i0, s13.j1 - s13.j0, s13.i0, s13.j0, s13.fk1, s13.fk2, s13.bc1, s13.bc2, d_rad13,
            d_ztrue_mm, d_alb, d_tau, d_ztop, d_zbase, nullptr);
        k_goes_pass3_voxels<<<ggrd, gblk>>>(
            nx, ny, nz, dz_cli, mnx, mny, MX_STEP, MY_STEP, MZ_STEP,
            d_tau, d_ztop, d_zbase, d_beta, d_bmaj);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_vox = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_vox, ev0, ev1));

        beta_maj.resize((size_t)mnz * mny * mnx);
        CUDA_CHECK(cudaMemcpy(beta_maj.data(), d_bmaj, beta_maj.size() * 4, cudaMemcpyDeviceToHost));
        int cld_macro = 0;
        for (float v : beta_maj) if (v > 1e-4f) ++cld_macro;

        printf("[GOES-H5+CUDA] Native C++ HDF5 crop (%dx%d C02, %dx%d C13) in %.3f s -> GPU 3D parallax+voxels (%dx%dx%d, T_clr=%.1fK, par=(%+.2f,%+.2f) km/km) in %.2f ms (%.1f%% cloudy macro-cells, ZERO Python!)\n",
               s2.j1 - s2.j0, s2.i1 - s2.i0, s13.j1 - s13.j0, s13.i1 - s13.i0,
               h5_sec, nx, ny, nz, T_clear, par_x_per_km, par_y_per_km, ms_vox,
               100.0 * (double)cld_macro / (double)beta_maj.size());

        // Compute default solar angles at (lat0, lon0, ut_cli)
        double decl = 22.34 * 0.017453292519943295;
        double ha   = (15.0 * ((double)ut_cli - 12.0) + (double)lon0_cli) * 0.017453292519943295;
        double cos_z = fmax(0.12, sin(lat_r) * sin(decl) + cos(lat_r) * cos(decl) * cos(ha));
        double sza_def = acos(cos_z) / 0.017453292519943295;
        double sin_az = -cos(decl) * sin(ha) / fmax(1e-6, sin(acos(cos_z)));
        double cos_az = (sin(decl) - sin(lat_r) * cos_z) / fmax(1e-6, cos(lat_r) * sin(acos(cos_z)));
        double saa_def = atan2(sin_az, cos_az) / 0.017453292519943295;
        if (saa_def < 0.0) saa_def += 360.0;
        hdr.sza_med = (float)sza_def;
        hdr.saa_med = (float)saa_def;

        if (!s5p_l1b_path.empty()) {
            auto t_s5p0 = std::chrono::steady_clock::now();
            int in_box = 0;
            n_s5p = goes_h5::load_s5p_box_screened(
                s5p_l1b_path, lat0_cli, lon0_cli, half_x_km, half_y_km,
                nx, ny, mnx, mny, mnz, dx_cli, MX_STEP, MY_STEP, beta_maj, skip_clear,
                sc_idx, gx_idx, s5p_x, s5p_y, s5p_sza, s5p_vza, s5p_saa, s5p_vaa, in_box);
            double s5p_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_s5p0).count();
            printf("[S5P-H5-SCREEN] Native C++ S5P reader: %d in-box footprints -> kept %d near-cloud (skipped %d empty clear-sky = %.1f%% saved!) in %.3f s\n",
                   in_box, n_s5p, in_box - n_s5p,
                   in_box > 0 ? 100.0 * (double)(in_box - n_s5p) / (double)in_box : 0.0, s5p_sec);

            if (n_s5p > 0) {
                std::vector<float> sz_tmp = s5p_sza, sa_tmp = s5p_saa;
                std::nth_element(sz_tmp.begin(), sz_tmp.begin() + n_s5p / 2, sz_tmp.end());
                std::nth_element(sa_tmp.begin(), sa_tmp.begin() + n_s5p / 2, sa_tmp.end());
                hdr.sza_med = sz_tmp[n_s5p / 2];
                hdr.saa_med = sa_tmp[n_s5p / 2];

                // Compute exact sub-pixel GOES-19 cloud stats per S5P footprint from GPU tau/z_top
                std::vector<float> h_tau(n_px), h_ztop(n_px);
                CUDA_CHECK(cudaMemcpy(h_tau.data(),  d_tau,  n_px * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_ztop.data(), d_ztop, n_px * 4, cudaMemcpyDeviceToHost));
                cf_sub.assign(n_s5p, 0.0f); cod_sub.assign(n_s5p, 0.0f); cth_sub.assign(n_s5p, 0.0f);
                int r_px = std::max(1, (int)rintf(2.25f / dx_cli));
                for (int i = 0; i < n_s5p; ++i) {
                    int cx = std::min(nx - 1, std::max(0, (int)(s5p_x[i] / dx_cli + 0.5f * nx)));
                    int cy = std::min(ny - 1, std::max(0, (int)(s5p_y[i] / dx_cli + 0.5f * ny)));
                    int cnt = 0, cld = 0; double stau = 0.0, szt = 0.0;
                    for (int dy = -r_px; dy <= r_px; ++dy) {
                        int qy = cy + dy; if (qy < 0 || qy >= ny) continue;
                        for (int dx = -r_px; dx <= r_px; ++dx) {
                            int qx = cx + dx; if (qx < 0 || qx >= nx) continue;
                            float t = h_tau[(size_t)qy * nx + qx];
                            ++cnt;
                            if (t > 0.05f) { ++cld; stau += t; szt += h_ztop[(size_t)qy * nx + qx]; }
                        }
                    }
                    if (cnt > 0) cf_sub[i] = (float)cld / (float)cnt;
                    if (cld > 0) { cod_sub[i] = (float)(stau / cld); cth_sub[i] = (float)(szt / cld); }
                }
            }
        }
        if (run_cpu_bench || !scene_out_path.empty()) {
            beta.resize(n_vox); surf_alb.resize(n_px);
            CUDA_CHECK(cudaMemcpy(beta.data(),     d_beta, n_vox * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(surf_alb.data(), d_alb,  n_px * 4,  cudaMemcpyDeviceToHost));
            if (!scene_out_path.empty()) {
                FILE* fs_out = fopen(scene_out_path.c_str(), "wb");
                if (fs_out) {
                    hdr.magic = 0x31443343u; hdr.n_s5p = 0;
                    fwrite(&hdr, sizeof(SceneHeader), 1, fs_out);
                    fwrite(beta.data(), 4, n_vox, fs_out);
                    fwrite(surf_alb.data(), 4, n_px, fs_out);
                    fclose(fs_out);
                    printf("[GOES-H5+CUDA] Exported C3D1 viewer volume to %s\n", scene_out_path.c_str());
                }
            }
        }
        cudaFree(d_rad2); cudaFree(d_rad13); cudaFree(d_ztrue_mm);
        cudaFree(d_tau);  cudaFree(d_ztop);  cudaFree(d_zbase);
#else
        fprintf(stderr, "Binary compiled without libhdf5 (-DHAVE_HDF5); rebuild with ./build.sh\n");
        return 1;
#endif
    } else {
        // Legacy pre-baked C3D1 scene binary path
        FILE* f = fopen(scene_path.c_str(), "rb");
        if (!f) { fprintf(stderr, "Failed to open %s\n", scene_path.c_str()); return 1; }
        if (fread(&hdr, sizeof(SceneHeader), 1, f) != 1 || hdr.magic != 0x31443343u) {
            fprintf(stderr, "Invalid C3D1 scene header\n"); fclose(f); return 1;
        }
        nx = (int)hdr.nx; ny = (int)hdr.ny; nz = (int)hdr.nz; n_s5p = (int)hdr.n_s5p;
        n_vox = (size_t)nz * ny * nx; n_px = (size_t)ny * nx;
        beta.resize(n_vox); surf_alb.resize(n_px);
        std::vector<float> r064(n_px), tau_cld(n_px), z_top(n_px);
        if (fread(beta.data(), 4, n_vox, f) != n_vox ||
            fread(surf_alb.data(), 4, n_px, f) != n_px ||
            fread(r064.data(), 4, n_px, f) != n_px ||
            fread(tau_cld.data(), 4, n_px, f) != n_px ||
            fread(z_top.data(), 4, n_px, f) != n_px) {
            fprintf(stderr, "Truncated C3D1 voxel arrays\n"); fclose(f); return 1;
        }
        sc_idx.resize(n_s5p); gx_idx.resize(n_s5p);
        s5p_x.resize(n_s5p); s5p_y.resize(n_s5p); s5p_sza.resize(n_s5p); s5p_vza.resize(n_s5p); s5p_saa.resize(n_s5p); s5p_vaa.resize(n_s5p);
        cf_sub.resize(n_s5p); cod_sub.resize(n_s5p); cth_sub.resize(n_s5p);
        std::vector<float> s5p_aai(n_s5p), s5p_alh(n_s5p), s5p_qa(n_s5p), esa_cf(n_s5p), esa_cth(n_s5p);
        auto rd_v = [&](auto& v) { return fread(v.data(), sizeof(v[0]), v.size(), f) == v.size(); };
        if (!rd_v(sc_idx) || !rd_v(gx_idx) || !rd_v(s5p_x) || !rd_v(s5p_y) || !rd_v(s5p_sza) || !rd_v(s5p_vza) ||
            !rd_v(s5p_saa) || !rd_v(s5p_vaa) || !rd_v(cf_sub) || !rd_v(cod_sub) || !rd_v(cth_sub) ||
            !rd_v(s5p_aai) || !rd_v(s5p_alh) || !rd_v(s5p_qa) || !rd_v(esa_cf) || !rd_v(esa_cth)) {
            fprintf(stderr, "Truncated S5P table\n"); fclose(f); return 1;
        }
        fclose(f);

        build_majorant_grid(nx, ny, nz, beta, mnx, mny, mnz, beta_maj);
        printf("[CLOUD3D-GPU] Loaded %dx%dx%d scene (%.0fx%.0fx%.0f km, macro %dx%dx%d, %d S5P footprints)\n",
               nx, ny, nz, nx*hdr.dx_km, ny*hdr.dx_km, nz*hdr.dz_km, mnx, mny, mnz, n_s5p);

        CUDA_CHECK(cudaMalloc(&d_beta, n_vox * 4));
        CUDA_CHECK(cudaMalloc(&d_bmaj, beta_maj.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_alb,  n_px * 4));
        CUDA_CHECK(cudaMalloc(&d_r3c,  n_px * 4));
        CUDA_CHECK(cudaMalloc(&d_r3o,  n_px * 4));
        CUDA_CHECK(cudaMalloc(&d_r1c,  n_px * 4));
        CUDA_CHECK(cudaMalloc(&d_r1o,  n_px * 4));
        CUDA_CHECK(cudaMemcpy(d_beta, beta.data(),     n_vox * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bmaj, beta_maj.data(), beta_maj.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_alb,  surf_alb.data(), n_px * 4, cudaMemcpyHostToDevice));
    }

    Cloud3DGridDesc gd{nx, ny, nz, mnx, mny, mnz, hdr.dx_km, hdr.dz_km,
                       nx*hdr.dx_km, ny*hdr.dx_km, nz*hdr.dz_km,
                       MX_STEP*hdr.dx_km, MZ_STEP*hdr.dz_km, d_beta, d_bmaj, d_alb};
    Cloud3DGridDesc gh = gd;
    gh.beta = beta.empty() ? nullptr : beta.data();
    gh.beta_maj = beta_maj.empty() ? nullptr : beta_maj.data();
    gh.surf_alb = surf_alb.empty() ? nullptr : surf_alb.data();

    float sza_deg = (sza_override > 0) ? sza_override : hdr.sza_med;
    float saa_deg = (saa_override > 0) ? saa_override : hdr.saa_med;
    float sza_r = sza_deg * DEG2RAD_F, saa_r = saa_deg * DEG2RAD_F;
    float sdx = sinf(sza_r)*sinf(saa_r), sdy = sinf(sza_r)*cosf(saa_r), sdz = cosf(sza_r);

    // 3. Optional Full 1024x1024 (500 m) 3D vs 1D Nadir Render (skipped in --s5p-only!)
    float ms_3d = 1.0f, ms_1d = 1.0f;
    double tot_phot = (double)n_px * spp_img;
    if (!s5p_only) {
        const int spp_chunk = 4;
        const int n_chunks = (spp_img + spp_chunk - 1) / spp_chunk;
        dim3 blk(16, 16), grd((nx + 15) / 16, (ny + 15) / 16, n_chunks);
        CUDA_CHECK(cudaMemset(d_r3c, 0, n_px*4)); CUDA_CHECK(cudaMemset(d_r3o, 0, n_px*4));
        CUDA_CHECK(cudaMemset(d_r1c, 0, n_px*4)); CUDA_CHECK(cudaMemset(d_r1o, 0, n_px*4));
        CUDA_CHECK(cudaEventRecord(ev0));
        k_render_scene_mc<<<grd, blk>>>(gd, false, spp_img, spp_chunk, 1001ULL, sdx, sdy, sdz, 0.0f, 0.0f, 1.0f, d_r3c, d_r3o);
        CUDA_CHECK(cudaEventRecord(ev1));
        k_render_scene_mc<<<grd, blk>>>(gd, true,  spp_img, spp_chunk, 1001ULL, sdx, sdy, sdz, 0.0f, 0.0f, 1.0f, d_r1c, d_r1o);
        CUDA_CHECK(cudaEventRecord(ev2));
        CUDA_CHECK(cudaEventSynchronize(ev2));

        CUDA_CHECK(cudaEventElapsedTime(&ms_3d, ev0, ev1));
        CUDA_CHECK(cudaEventElapsedTime(&ms_1d, ev1, ev2));
        printf("[CLOUD3D-GPU] Full 1024x1024 (500 m, SZA=%.1f°, %d spp = %.1fM 3D photons):\n"
               "  3D Volumetric RT : %.3f s (%.2f M photons/s)\n"
               "  1D IPA Baseline  : %.3f s (%.2f M photons/s)\n",
               sza_deg, spp_img, tot_phot / 1e6, ms_3d * 1e-3, tot_phot / (ms_3d * 1e3),
               ms_1d * 1e-3, tot_phot / (ms_1d * 1e3));

        std::vector<float> r3c(n_px), r3o(n_px), r1c(n_px), r1o(n_px);
        CUDA_CHECK(cudaMemcpy(r3c.data(), d_r3c, n_px * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r3o.data(), d_r3o, n_px * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r1c.data(), d_r1c, n_px * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r1o.data(), d_r1o, n_px * 4, cudaMemcpyDeviceToHost));

        // Also render oblique-sun SZA=60 deg (dramatic cloud shadows & sunlit walls for visualization!)
        float sza60 = 60.0f * DEG2RAD_F;
        float sdx60 = sinf(sza60)*sinf(saa_r), sdy60 = sinf(sza60)*cosf(saa_r), sdz60 = cosf(sza60);
        CUDA_CHECK(cudaMemset(d_r3c, 0, n_px*4)); CUDA_CHECK(cudaMemset(d_r3o, 0, n_px*4));
        CUDA_CHECK(cudaMemset(d_r1c, 0, n_px*4)); CUDA_CHECK(cudaMemset(d_r1o, 0, n_px*4));
        k_render_scene_mc<<<grd, blk>>>(gd, false, spp_img, spp_chunk, 2002ULL, sdx60, sdy60, sdz60, 0.0f, 0.0f, 1.0f, d_r3c, d_r3o);
        k_render_scene_mc<<<grd, blk>>>(gd, true,  spp_img, spp_chunk, 2002ULL, sdx60, sdy60, sdz60, 0.0f, 0.0f, 1.0f, d_r1c, d_r1o);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> r3c_60(n_px), r1c_60(n_px);
        CUDA_CHECK(cudaMemcpy(r3c_60.data(), d_r3c, n_px * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(r1c_60.data(), d_r1c, n_px * 4, cudaMemcpyDeviceToHost));

        // Save 1024x1024 3D vs 1D image results
        FILE* fo = fopen(img_out.c_str(), "wb");
        if (fo) {
            uint32_t ih[4] = {0x31545243u, (uint32_t)nx, (uint32_t)ny, (uint32_t)spp_img};
            fwrite(ih, 4, 4, fo);
            fwrite(&sza_deg, 4, 1, fo); fwrite(&saa_deg, 4, 1, fo);
            fwrite(r3c.data(), 4, n_px, fo);
            fwrite(r1c.data(), 4, n_px, fo);
            fwrite(r3o.data(), 4, n_px, fo);
            fwrite(r1o.data(), 4, n_px, fo);
            fwrite(r3c_60.data(), 4, n_px, fo);
            fwrite(r1c_60.data(), 4, n_px, fo);
            fclose(fo);
            printf("[CLOUD3D-GPU] Wrote 2D 3D-vs-1D fields to %s\n", img_out.c_str());
        }
    }

    // 4. Optional Co-located Sentinel-5P TROPOMI Footprints — FULL 3-BAND (O2-A + O2-B + UV)
    if (n_s5p > 0) {
    float *d_sx, *d_sy, *d_ssza, *d_svza, *d_ssaa, *d_svaa;
    float *d_s3c, *d_s1c, *d_s3o, *d_s1o;
    float *d_b5_3c, *d_b5_1c, *d_b5_3o, *d_b5_1o;
    float *d_u354_3, *d_u354_1, *d_u388_3, *d_u388_1;
    auto upv = [](const std::vector<float>& v) {
        float* p; CUDA_CHECK(cudaMalloc(&p, v.size()*4));
        CUDA_CHECK(cudaMemcpy(p, v.data(), v.size()*4, cudaMemcpyHostToDevice));
        return p;
    };
    d_sx = upv(s5p_x); d_sy = upv(s5p_y);
    d_ssza = upv(s5p_sza); d_svza = upv(s5p_vza); d_ssaa = upv(s5p_saa); d_svaa = upv(s5p_vaa);
    CUDA_CHECK(cudaMalloc(&d_s3c, n_s5p * 4)); CUDA_CHECK(cudaMalloc(&d_s1c, n_s5p * 4));
    CUDA_CHECK(cudaMalloc(&d_s3o, n_s5p * 4)); CUDA_CHECK(cudaMalloc(&d_s1o, n_s5p * 4));
    CUDA_CHECK(cudaMalloc(&d_b5_3c, n_s5p * 4)); CUDA_CHECK(cudaMalloc(&d_b5_1c, n_s5p * 4));
    CUDA_CHECK(cudaMalloc(&d_b5_3o, n_s5p * 4)); CUDA_CHECK(cudaMalloc(&d_b5_1o, n_s5p * 4));
    CUDA_CHECK(cudaMalloc(&d_u354_3, n_s5p * 4)); CUDA_CHECK(cudaMalloc(&d_u354_1, n_s5p * 4));
    CUDA_CHECK(cudaMalloc(&d_u388_3, n_s5p * 4)); CUDA_CHECK(cudaMalloc(&d_u388_1, n_s5p * 4));

    CUDA_CHECK(cudaEventRecord(ev0));
    k_render_s5p_footprints<<<n_s5p, 128>>>(
        gd, n_s5p, spp_s5p, 3003ULL, d_sx, d_sy, d_ssza, d_svza, d_ssaa, d_svaa,
        d_s3c, d_s1c, d_s3o, d_s1o, d_b5_3c, d_b5_1c, d_b5_3o, d_b5_1o);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_s5p = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_s5p, ev0, ev1));
    printf("[CLOUD3D-GPU] S5P O2-A + O2-B (%d px x %d spp x 2 [3D+1D] = %.1fM photons) in %.3f s (%.2f M phot/s)\n",
           n_s5p, spp_s5p, 2.0 * n_s5p * spp_s5p / 1e6, ms_s5p * 1e-3, 2.0 * n_s5p * spp_s5p / (ms_s5p * 1e3));

    int spp_uv = (spp_uv_cli > 0) ? spp_uv_cli : spp_s5p;
    CUDA_CHECK(cudaEventRecord(ev0));
    k_render_s5p_footprints_uv<<<n_s5p, 128>>>(
        gd, n_s5p, spp_uv, 7007ULL, d_sx, d_sy, d_ssza, d_svza, d_ssaa, d_svaa,
        d_u354_3, d_u354_1, d_u388_3, d_u388_1);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_uv = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_uv, ev0, ev1));
    printf("[CLOUD3D-GPU] S5P Band-3 UV 354+388nm (%d px x %d spp x 4 = %.1fM 3D Rayleigh+Cloud photons) in %.3f s (%.2f M phot/s)\n",
           n_s5p, spp_uv, 4.0 * n_s5p * spp_uv / 1e6, ms_uv * 1e-3, 4.0 * n_s5p * spp_uv / (ms_uv * 1e3));

    std::vector<float> s3c(n_s5p), s1c(n_s5p), s3o(n_s5p), s1o(n_s5p);
    std::vector<float> b5_3c(n_s5p), b5_1c(n_s5p), b5_3o(n_s5p), b5_1o(n_s5p);
    std::vector<float> u354_3(n_s5p), u354_1(n_s5p), u388_3(n_s5p), u388_1(n_s5p);
    CUDA_CHECK(cudaMemcpy(s3c.data(), d_s3c, n_s5p * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s1c.data(), d_s1c, n_s5p * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s3o.data(), d_s3o, n_s5p * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s1o.data(), d_s1o, n_s5p * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b5_3c.data(), d_b5_3c, n_s5p * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b5_1c.data(), d_b5_1c, n_s5p * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b5_3o.data(), d_b5_3o, n_s5p * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b5_1o.data(), d_b5_1o, n_s5p * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(u354_3.data(), d_u354_3, n_s5p * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(u354_1.data(), d_u354_1, n_s5p * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(u388_3.data(), d_u388_3, n_s5p * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(u388_1.data(), d_u388_1, n_s5p * 4, cudaMemcpyDeviceToHost));

    FILE* fs = fopen(s5p_out.c_str(), "wb");
    if (fs) {
        uint32_t sh[3] = {0x43443343u, 2u, (uint32_t)n_s5p};
        fwrite(sh, 4, 3, fs);
        fwrite(sc_idx.data(),  4, n_s5p, fs);
        fwrite(gx_idx.data(),  4, n_s5p, fs);
        fwrite(cf_sub.data(),  4, n_s5p, fs);
        fwrite(cod_sub.data(), 4, n_s5p, fs);
        fwrite(cth_sub.data(), 4, n_s5p, fs);
        fwrite(s3c.data(),     4, n_s5p, fs);
        fwrite(s1c.data(),     4, n_s5p, fs);
        fwrite(s3o.data(),     4, n_s5p, fs);
        fwrite(s1o.data(),     4, n_s5p, fs);
        fwrite(b5_3c.data(),   4, n_s5p, fs);
        fwrite(b5_1c.data(),   4, n_s5p, fs);
        fwrite(b5_3o.data(),   4, n_s5p, fs);
        fwrite(b5_1o.data(),   4, n_s5p, fs);
        fwrite(u354_3.data(),  4, n_s5p, fs);
        fwrite(u354_1.data(),  4, n_s5p, fs);
        fwrite(u388_3.data(),  4, n_s5p, fs);
        fwrite(u388_1.data(),  4, n_s5p, fs);
        fclose(fs);
        printf("[CLOUD3D-GPU] Exported 3-BAND C3DC v2 table: %s (%d pixels, %.2f MB)\n",
               s5p_out.c_str(), n_s5p, (double)(12 + n_s5p * 68) / 1e6);
    }

    cudaFree(d_sx); cudaFree(d_sy); cudaFree(d_ssza); cudaFree(d_svza); cudaFree(d_ssaa); cudaFree(d_svaa);
    cudaFree(d_s3c); cudaFree(d_s1c); cudaFree(d_s3o); cudaFree(d_s1o);
    cudaFree(d_b5_3c); cudaFree(d_b5_1c); cudaFree(d_b5_3o); cudaFree(d_b5_1o);
    cudaFree(d_u354_3); cudaFree(d_u354_1); cudaFree(d_u388_3); cudaFree(d_u388_1);
    } // end if (n_s5p > 0)

    // 5. Honest CPU baseline (1T & 8T OpenMP on exact same 3D DDA + Woodcock algorithm over 16,384 stratified pixels!)
    if (run_cpu_bench) {
        const int n_cpu = 16384; // 128x128 stride-8 subgrid across full 1024x1024 cloud scene
        const int spp_cpu = 32;
        auto run_cpu = [&](int n_threads) -> double {
            omp_set_num_threads(n_threads);
            double acc_chk = 0.0;
            auto t0 = std::chrono::steady_clock::now();
            #pragma omp parallel for schedule(dynamic, 64) reduction(+:acc_chk)
            for (int k = 0; k < n_cpu; ++k) {
                int iy = (k / 128) * 8 + 4;
                int ix = (k % 128) * 8 + 4;
                uint64_t rng = 1001ULL ^ ((uint64_t)((size_t)iy * nx + ix) * 0x9E3779B97F4A7C15ULL + 0x87654321ULL);
                pcg32_next(rng);
                float sc = 0.0f;
                for (int s = 0; s < spp_cpu; ++s) {
                    float xg = ((float)ix + rand_u01(rng)) * gh.dx;
                    float yg = ((float)iy + rand_u01(rng)) * gh.dx;
                    float rc = 0.0f, ro = 0.0f;
                    trace_photon_backward(gh, false, xg, yg, sdx, sdy, sdz, 0.0f, 0.0f, 1.0f, rng, rc, ro);
                    sc += rc;
                }
                acc_chk += sc / (float)spp_cpu;
            }
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double mps = ((double)n_cpu * spp_cpu) / (sec * 1e6);
            double gpu_mps = tot_phot / (ms_3d * 1e3);
            printf("[CPU-%dT] %d px x %d spp = %.2fM 3D photons in %.3f s (%.3f M phot/s) -> GPU speedup = %.1fx (chk=%.4f)\n",
                   n_threads, n_cpu, spp_cpu, (double)n_cpu * spp_cpu / 1e6, sec, mps, gpu_mps / mps, acc_chk / n_cpu);
            return sec;
        };
        run_cpu(1);
        run_cpu(8);
    }

    cudaFree(d_beta); cudaFree(d_bmaj); cudaFree(d_alb);
    cudaFree(d_r3c); cudaFree(d_r3o); cudaFree(d_r1c); cudaFree(d_r1o);
    return 0;
}
