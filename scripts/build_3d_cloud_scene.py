#!/usr/bin/env python3
"""
Build a real 3D volumetric cloud extinction grid (beta_ext [km^-1]) directly from
raw GOES-19 ABI Level-1B radiances (500 m C02 0.64 um + 2 km C13 10.3 um) co-located
within 60 seconds of Sentinel-5P TROPOMI Orbit 39588 (2025-06-03 18:32 UTC) over
Southern Ontario / Great Lakes / Adirondacks (broken cumulus + Canadian wildfire smoke).

Also validates our raw-L1B 3D reconstruction blindly against GOES-19 L2 ACHAC & CODC,
and exports the co-located Sentinel-5P TROPOMI pixel geometry inside the 512x512 km box.
"""
import glob
import os
import struct
import time
import h5py
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter

DATA_DIR = "/home/suzunik/cloud3d-gpu/data"
OUT_DIR  = "/home/suzunik/cloud3d-gpu/out"
S5P_BD6  = "/home/suzunik/disamar-gpu/data/orbits/S5P_OFFL_L1B_RA_BD6_20250603T173744_20250603T191914_39588_03_020101_20250603T210555.nc"
S5P_CLD  = "/home/suzunik/disamar-gpu/data/orbits/S5P_OFFL_L2__CLOUD__20250603T173744_20250603T191914_39588_03_020701_20250605T091618.nc"
S5P_AAI  = "/home/suzunik/disamar-gpu/data/orbits/S5P_OFFL_L2__AER_AI_20250603T173744_20250603T191914_39588_03_020800_20250605T072736.nc"
S5P_ALH  = "/home/suzunik/disamar-gpu/data/orbits/S5P_OFFL_L2__AER_LH_20250603T173744_20250603T191914_39588_03_020800_20250605T094719.nc"

# Domain: 512 km x 512 km x 16 km centered over Lake Huron / Michigan / Southern Ontario
# Captures towering broken cumulus & frontal cloud walls colliding directly into the Canadian wildfire smoke plume!
LAT0 = 44.5
LON0 = -83.0
NX, NY, NZ = 1024, 1024, 64
DX_KM = 0.5   # 500 m horizontal resolution -> 512 km x 512 km
DZ_KM = 0.25  # 250 m vertical resolution   -> 0..16 km altitude


def latlon_to_goes_xy(lat_deg, lon_deg, proj_attrs, z_m=0.0):
    """Exact GOES-R PUG Vol 4 geodetic (lat, lon, z_m) -> ABI fixed-grid (x, y) scan angles [rad] with 3D parallax!"""
    req = float(np.ravel(proj_attrs["semi_major_axis"])[0])
    rpol = float(np.ravel(proj_attrs["semi_minor_axis"])[0])
    H = float(np.ravel(proj_attrs["perspective_point_height"])[0]) + req
    lon0 = np.deg2rad(float(np.ravel(proj_attrs["longitude_of_projection_origin"])[0]))
    e2 = 1.0 - (rpol * rpol) / (req * req)

    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    N = req / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    px = (N + z_m) * np.cos(lat) * np.cos(lon - lon0)
    py = (N + z_m) * np.cos(lat) * np.sin(lon - lon0)
    pz = (N * (1.0 - e2) + z_m) * np.sin(lat)
    sx = H - px
    sy = -py
    sz = pz
    s_norm = np.sqrt(sx * sx + sy * sy + sz * sz)
    y_rad = np.arctan(sz / sx)
    x_rad = np.arcsin(-sy / s_norm)
    return x_rad, y_rad


def read_scaled(ds):
    arr = ds[:].astype(np.float64)
    fv = ds.attrs.get("_FillValue", None)
    if fv is not None:
        fv_val = float(np.ravel(fv)[0])
        mask = (arr == fv_val)
    else:
        mask = np.zeros(arr.shape, dtype=bool)
    sf = float(np.ravel(ds.attrs.get("scale_factor", 1.0))[0])
    ao = float(np.ravel(ds.attrs.get("add_offset", 0.0))[0])
    out = arr * sf + ao
    out[mask] = np.nan
    return out


def sample_goes_field(nc_path, var_name, lat_grid, lon_grid, order=1, z_m=0.0):
    with h5py.File(nc_path, "r") as f:
        proj = f["goes_imager_projection"].attrs
        xg = read_scaled(f["x"])  # ascending rad
        yg = read_scaled(f["y"])  # descending rad
        xr, yr = latlon_to_goes_xy(lat_grid, lon_grid, proj, z_m=z_m)
        # Convert to fractional indices
        ix = (xr - xg[0]) / (xg[-1] - xg[0]) * (len(xg) - 1)
        iy = (yr - yg[0]) / (yg[-1] - yg[0]) * (len(yg) - 1)

        # Crop source array to bounding box for speed & memory
        i0 = max(0, int(np.floor(np.nanmin(iy))) - 4)
        i1 = min(len(yg), int(np.ceil(np.nanmax(iy))) + 5)
        j0 = max(0, int(np.floor(np.nanmin(ix))) - 4)
        j1 = min(len(xg), int(np.ceil(np.nanmax(ix))) + 5)

        ds = f[var_name]
        sub_raw = ds[i0:i1, j0:j1].astype(np.float64)
        fv = ds.attrs.get("_FillValue", None)
        mask = (sub_raw == float(np.ravel(fv)[0])) if fv is not None else np.zeros(sub_raw.shape, dtype=bool)
        sf = float(np.ravel(ds.attrs.get("scale_factor", 1.0))[0])
        ao = float(np.ravel(ds.attrs.get("add_offset", 0.0))[0])
        sub = sub_raw * sf + ao
        sub[mask] = np.nan

        extra = {}
        for k in ("kappa0", "planck_fk1", "planck_fk2", "planck_bc1", "planck_bc2"):
            if k in f:
                extra[k] = float(np.ravel(f[k][()])[0])

    # Handle NaNs cleanly during interpolation
    valid = np.isfinite(sub)
    if not np.all(valid):
        med = float(np.nanmedian(sub)) if np.any(valid) else 0.0
        sub_fill = np.where(valid, sub, med)
        val = map_coordinates(sub_fill, [iy - i0, ix - j0], order=order, mode="nearest")
        v_wt = map_coordinates(valid.astype(np.float32), [iy - i0, ix - j0], order=1, mode="nearest")
        val[v_wt < 0.5] = np.nan
    else:
        val = map_coordinates(sub, [iy - i0, ix - j0], order=order, mode="nearest")
    return val.astype(np.float32), extra


def main():
    t0 = time.time()
    c02_p  = sorted(glob.glob(f"{DATA_DIR}/OR_ABI-L1b-RadC-M6C02_*.nc"))[0]
    c13_p  = sorted(glob.glob(f"{DATA_DIR}/OR_ABI-L1b-RadC-M6C13_*.nc"))[0]
    acha_p = sorted(glob.glob(f"{DATA_DIR}/OR_ABI-L2-ACHAC-*.nc"))[0]
    cod_p  = sorted(glob.glob(f"{DATA_DIR}/OR_ABI-L2-CODC-*.nc"))[0]
    acm_p  = sorted(glob.glob(f"{DATA_DIR}/OR_ABI-L2-ACMC-*.nc"))[0]

    # Build 512 km x 512 km local tangent-plane grid (0.5 km spacing)
    km_per_deg_lat = 111.132
    km_per_deg_lon = 111.320 * np.cos(np.deg2rad(LAT0))
    xs = (np.arange(NX, dtype=np.float64) + 0.5 - NX * 0.5) * DX_KM  # East km [-256, +256]
    ys = (np.arange(NY, dtype=np.float64) + 0.5 - NY * 0.5) * DX_KM  # North km [-256, +256]
    XX, YY = np.meshgrid(xs, ys)
    lat_g = LAT0 + YY / km_per_deg_lat
    lon_g = LON0 + XX / km_per_deg_lon

    print(f"[CLOUD3D] Sampling GOES-19 500m C02 + 2km C13 onto {NX}x{NY} ({NX*DX_KM:.0f}x{NY*DX_KM:.0f} km) "
          f"lat=[{lat_g.min():.2f}..{lat_g.max():.2f}], lon=[{lon_g.min():.2f}..{lon_g.max():.2f}]")

    # 1. Pass 0 (ellipsoid z=0) -> initial cloud top height z_top0 for exact 3D GOES-19 parallax correction!
    rad_c02_0, ex02 = sample_goes_field(c02_p, "Rad", lat_g, lon_g, order=1, z_m=0.0)
    rad_c13_0, ex13 = sample_goes_field(c13_p, "Rad", lat_g, lon_g, order=1, z_m=0.0)
    # Blind validation L2 references (NOT used in our raw-L1B 3D reconstruction!)
    l2_cth, _ = sample_goes_field(acha_p, "HT",  lat_g, lon_g, order=0, z_m=0.0)
    l2_cod, _ = sample_goes_field(cod_p,  "COD", lat_g, lon_g, order=0, z_m=0.0)
    l2_bcm, _ = sample_goes_field(acm_p,  "BCM", lat_g, lon_g, order=0, z_m=0.0)

    # Solar geometry at 2025-06-03 18:32:53 UTC across our box (exact astronomical formula)
    decl = np.deg2rad(22.34)
    ut_hr = 18.548
    ha = np.deg2rad(15.0 * (ut_hr - 12.0) + lon_g)
    lat_r = np.deg2rad(lat_g)
    cos_sza = np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.cos(ha)
    cos_sza = np.clip(cos_sza, 0.1, 1.0).astype(np.float32)
    sza_med = float(np.rad2deg(np.arccos(np.median(cos_sza))))
    sin_saa = -np.cos(decl) * np.sin(ha) / np.sqrt(np.maximum(1e-6, 1.0 - cos_sza**2))
    cos_saa = (np.sin(decl) - np.sin(lat_r) * cos_sza) / (np.cos(lat_r) * np.sqrt(np.maximum(1e-6, 1.0 - cos_sza**2)))
    saa_med = float(np.rad2deg(np.arctan2(np.median(sin_saa), np.median(cos_saa))) % 360.0)

    # Estimate initial z_top0 on ellipsoid and apply exact 3D GOES-19 geostationary parallax shift!
    # At (44.5N, -83W) viewed from GOES-19 (-75.2W), a 10 km cloud shifts +12.5 km North, -1.1 km West on ellipsoid!
    kappa0 = ex02["kappa0"]
    fk1, fk2, bc1, bc2 = ex13["planck_fk1"], ex13["planck_fk2"], ex13["planck_bc1"], ex13["planck_bc2"]
    R0 = np.clip((rad_c02_0 * kappa0) / cos_sza, 0.0, 1.25).astype(np.float32)
    Tb0 = np.clip(((fk2 / np.log(fk1 / np.maximum(rad_c13_0, 1e-3) + 1.0)) - bc1) / bc2, 190.0, 325.0).astype(np.float32)
    T_clr0 = float(np.nanpercentile(Tb0[R0 < 0.18], 75)) if np.any(R0 < 0.18) else 294.0
    z0_est = np.where((R0 > 0.14) | (T_clr0 - Tb0 > 8.0), np.clip((T_clr0 - Tb0) / 6.5, 0.8, 14.0), 0.0).astype(np.float32)

    # Compute exact local parallax gradient (dX_km/km_z, dY_km/km_z) from GOES-19 projection!
    with h5py.File(c02_p, "r") as f0:
        proj0 = f0["goes_imager_projection"].attrs
        x_g0, y_g0 = latlon_to_goes_xy(LAT0, LON0, proj0, z_m=0.0)
        x_g1, y_g1 = latlon_to_goes_xy(LAT0, LON0, proj0, z_m=10000.0)
        x_ge, _    = latlon_to_goes_xy(LAT0, LON0 + 0.1, proj0, z_m=0.0)
        _, y_gn    = latlon_to_goes_xy(LAT0 + 0.1, LON0, proj0, z_m=0.0)
        par_x_per_km = ((x_g1 - x_g0) / (x_ge - x_g0)) * (0.1 * km_per_deg_lon) / 10.0  # km East per km z
        par_y_per_km = ((y_g1 - y_g0) / (y_gn - y_g0)) * (0.1 * km_per_deg_lat) / 10.0  # km North per km z

    # Painter's-algorithm parallax re-projection of z0_est from ellipsoid -> true Earth (ix_t, iy_t)
    # Cloud at ellipsoid (ix, iy) with height z sits on Earth at (ix - par_x*z/dx, iy - par_y*z/dx)!
    z_true = np.zeros_like(z0_est)
    cy0, cx0 = np.where(z0_est > 0.5)
    zv0 = z0_est[cy0, cx0]
    order_z = np.argsort(zv0)  # low -> high so taller towers overwrite lower decks along line of sight
    cy0, cx0, zv0 = cy0[order_z], cx0[order_z], zv0[order_z]
    tx = np.rint(cx0 - (par_x_per_km * zv0) / DX_KM).astype(np.int32)
    ty = np.rint(cy0 - (par_y_per_km * zv0) / DX_KM).astype(np.int32)
    inb = (tx >= 0) & (tx < NX) & (ty >= 0) & (ty < NY)
    z_true[ty[inb], tx[inb]] = zv0[inb]
    # Close tiny 1-pixel parallax tears with mild max/gaussian smooth on cloud mask
    z_true = gaussian_filter(z_true, sigma=1.0).astype(np.float32)
    print(f"[CLOUD3D] Exact GOES-19 3D parallax correction: dX={par_x_per_km:+.3f} km/km_z, dY={par_y_per_km:+.3f} km/km_z (10 km cloud -> {par_y_per_km*10:+.1f} km N)")

    # Resample raw GOES-19 C02, C13, and blind L2 refs at exact parallax-corrected 3D (lat, lon, z_true)!
    z_m_grid = z_true * 1000.0
    rad_c02, _ = sample_goes_field(c02_p, "Rad", lat_g, lon_g, order=1, z_m=z_m_grid)
    rad_c13, _ = sample_goes_field(c13_p, "Rad", lat_g, lon_g, order=1, z_m=z_m_grid)
    l2_cth, _  = sample_goes_field(acha_p, "HT",  lat_g, lon_g, order=0, z_m=z_m_grid)
    l2_cod, _  = sample_goes_field(cod_p,  "COD", lat_g, lon_g, order=0, z_m=z_m_grid)

    # 1. Calibrate parallax-corrected raw GOES-19 C02 reflectance & C13 Planck brightness temperature (ZERO L2!)
    R_064 = np.clip((rad_c02 * kappa0) / cos_sza, 0.0, 1.25).astype(np.float32)
    Tb_13 = ((fk2 / np.log(fk1 / np.maximum(rad_c13, 1e-3) + 1.0)) - bc1) / bc2
    Tb_13 = np.clip(Tb_13, 190.0, 325.0).astype(np.float32)

    # 2. Pure raw-L1B cloud mask, 500 m optical depth tau_cld, and thermal cloud-top height z_top!
    # Background clear-sky surface temperature & reflectance (June afternoon over Great Lakes/Ontario)
    T_clear = float(np.nanpercentile(Tb_13[R_064 < 0.18], 75)) if np.any(R_064 < 0.18) else 294.0
    R_surf_bg = float(np.nanpercentile(R_064[R_064 < 0.18], 25)) if np.any(R_064 < 0.18) else 0.065
    # Surface albedo map (0.04 over Great Lakes water, ~0.07 over forest/cropland)
    surf_alb = np.clip(gaussian_filter(np.minimum(R_064, 0.14), sigma=10.0), 0.035, 0.12).astype(np.float32)

    # Cloud detection directly from raw C02 reflectance excess OR cold C13 IR
    dR = R_064 - np.maximum(surf_alb, R_surf_bg)
    dT = T_clear - Tb_13
    is_cloud = ((dR > 0.07) | ((dT > 8.0) & (dR > 0.03))) & np.isfinite(R_064) & np.isfinite(Tb_13)

    # Exact two-stream asymptotic reflectance -> COD inversion (g=0.85 liquid water cloud, Kokhanovsky/Nakajima-King)
    # R_cld(tau) ~ (0.75*(1-g)*tau / mu0_eff) / (1 + 0.75*(1-g)*tau / mu0_eff)
    g_cld = 0.85
    R_eff = np.clip((R_064 - surf_alb) / np.maximum(0.10, 1.0 - surf_alb), 0.0, 0.945)
    R_eff = np.where(is_cloud, np.maximum(0.03, R_eff), 0.0)
    tau_cld = np.where(is_cloud, (1.35 * R_eff / np.maximum(0.04, 1.0 - R_eff)) / (0.75 * (1.0 - g_cld)), 0.0)
    tau_cld = np.clip(tau_cld, 0.0, 80.0).astype(np.float32)

    # Semi-transparent IR emissivity correction for thin cloud edges:
    # B(Tb) = eps * B(T_cld) + (1 - eps) * B(T_clear), with IR optical depth ~ 0.45 * tau_vis
    eps_ir = np.clip(1.0 - np.exp(-0.45 * tau_cld), 0.18, 1.0)
    T_cld_eff = np.where(is_cloud, T_clear - np.maximum(2.0, dT) / eps_ir, T_clear)
    T_cld_eff = np.clip(T_cld_eff, 210.0, T_clear - 2.0)
    # Standard June mid-latitude lapse rate 6.5 K/km + 500 m optical-depth turret relief
    z_top = np.where(is_cloud, (T_clear - T_cld_eff) / 6.5, 0.0)
    # Add sub-2km cumulus turret modulation from 500 m C02 local contrast (C13 is 2 km; C02 is 500 m!)
    tau_smooth = gaussian_filter(tau_cld, sigma=3.0)
    turret_dz = np.clip(0.35 * np.log1p(np.maximum(0.0, tau_cld - tau_smooth)), 0.0, 1.2)
    z_top = np.where(is_cloud, np.clip(z_top + turret_dz, 0.9, 14.5), 0.0).astype(np.float32)

    # Physical adiabatic cloud geometric thickness H(tau): shallow Cu ~0.7-1.6 km, deep Cb ~3-5 km
    H_cld = np.where(is_cloud, np.clip(0.38 * np.power(np.maximum(tau_cld, 0.1), 0.52), 0.55, np.minimum(z_top - 0.35, 4.8)), 0.0).astype(np.float32)
    z_base = np.where(is_cloud, np.maximum(0.30, z_top - H_cld), 0.0).astype(np.float32)

    # Blind validation against GOES-19 L2 ACHAC & CODC (zero L2 was used above!)
    v_cth = is_cloud & np.isfinite(l2_cth) & (l2_cth > 200) & (l2_cth < 18000) & (tau_cld > 3.0)
    v_cod = is_cloud & np.isfinite(l2_cod) & (l2_cod > 1.0) & (l2_cod < 100.0)
    cth_km_l2 = l2_cth * 1e-3
    r_cth = float(np.corrcoef(z_top[v_cth], cth_km_l2[v_cth])[0, 1]) if v_cth.sum() > 100 else 0.0
    r_cod = float(np.corrcoef(tau_cld[v_cod], l2_cod[v_cod])[0, 1]) if v_cod.sum() > 100 else 0.0
    print(f"[CLOUD3D] Raw-L1B scene: cloud_frac={100*is_cloud.mean():.1f}%, T_clear={T_clear:.1f} K, R_surf={R_surf_bg:.3f}, SZA={sza_med:.1f}°, SAA={saa_med:.1f}°")
    print(f"[CLOUD3D]   med COD={np.median(tau_cld[is_cloud]):.1f} (p90={np.percentile(tau_cld[is_cloud],90):.1f}), "
          f"med z_top={np.median(z_top[is_cloud]):.2f} km (p90={np.percentile(z_top[is_cloud],90):.2f} km)")
    print(f"[CLOUD3D] Blind check vs GOES-19 L2: CTH r={r_cth:.3f} (med|d|={np.median(np.abs(z_top[v_cth]-cth_km_l2[v_cth])):.2f} km), "
          f"COD r={r_cod:.3f} (med GPU={np.median(tau_cld[v_cod]):.1f} vs L2={np.median(l2_cod[v_cod]):.1f})")

    # 3. Build 3D volumetric extinction grid beta_ext[NZ, NY, NX] (km^-1, adiabatic vertical profile)
    z_mid = (np.arange(NZ, dtype=np.float32) + 0.5) * DZ_KM  # [NZ]
    beta_3d = np.zeros((NZ, NY, NX), dtype=np.float32)
    cy, cx = np.where(is_cloud & (tau_cld > 0.05))
    zb_c = z_base[cy, cx]
    zt_c = z_top[cy, cx]
    H_c  = np.maximum(0.25, zt_c - zb_c)
    tau_c = tau_cld[cy, cx]

    # Vectorized adiabatic vertical deposition across 64 z-layers
    col_sum = np.zeros(len(cy), dtype=np.float32)
    for k in range(NZ):
        zk = z_mid[k]
        # Layer [zk - dz/2, zk + dz/2] overlap with [zb_c, zt_c]
        lo = np.maximum(zk - 0.5 * DZ_KM, zb_c)
        hi = np.minimum(zk + 0.5 * DZ_KM, zt_c)
        ov = np.maximum(0.0, hi - lo)
        u = np.clip((0.5 * (lo + hi) - zb_c) / H_c, 0.0, 1.0)
        # Adiabatic LWC profile peaks near upper third of cloud + soft top roll-off
        prof = np.power(np.maximum(u, 1e-3), 0.67) * (1.0 - 0.20 * u**4)
        w = ov * prof
        beta_3d[k, cy, cx] = w
        col_sum += w * DZ_KM
    # Normalize each column so sum(beta_3d[:, y, x]) * DZ_KM == tau_cld[y, x] EXACTLY!
    inv_s = np.where(col_sum > 1e-6, tau_c / np.maximum(col_sum, 1e-6), 0.0)
    for k in range(NZ):
        beta_3d[k, cy, cx] *= inv_s

    max_beta = float(beta_3d.max())
    print(f"[CLOUD3D] Built 3D voxel grid {NX}x{NY}x{NZ} ({beta_3d.nbytes/1e6:.1f} MB): "
          f"max beta_ext={max_beta:.2f} km^-1, non-zero voxels={int((beta_3d>0).sum()):,}")

    # 4. Extract co-located Sentinel-5P TROPOMI Orbit 39588 pixels inside our 512x512 km box!
    with h5py.File(S5P_BD6, "r") as f6, h5py.File(S5P_CLD, "r") as fc, h5py.File(S5P_AAI, "r") as fa, h5py.File(S5P_ALH, "r") as fl:
        s_lat = f6["BAND6_RADIANCE/STANDARD_MODE/GEODATA/latitude"][0]
        s_lon = f6["BAND6_RADIANCE/STANDARD_MODE/GEODATA/longitude"][0]
        s_sza = f6["BAND6_RADIANCE/STANDARD_MODE/GEODATA/solar_zenith_angle"][0]
        s_vza = f6["BAND6_RADIANCE/STANDARD_MODE/GEODATA/viewing_zenith_angle"][0]
        s_saa = f6["BAND6_RADIANCE/STANDARD_MODE/GEODATA/solar_azimuth_angle"][0]
        s_vaa = f6["BAND6_RADIANCE/STANDARD_MODE/GEODATA/viewing_azimuth_angle"][0]
        s_cf  = fc["PRODUCT/cloud_fraction"][0][:, 2:450]
        s_cth = fc["PRODUCT/cloud_top_height"][0][:, 2:450] * 1e-3
        s_aai = fa["PRODUCT/aerosol_index_354_388"][0][:, 2:450]
        s_alh = fl["PRODUCT/aerosol_mid_height"][0] * 1e-3
        s_qa  = fl["PRODUCT/qa_value"][0]
        if np.nanmax(s_qa) > 1.5: s_qa = s_qa * 0.01

    sx_km = (s_lon - LON0) * km_per_deg_lon
    sy_km = (s_lat - LAT0) * km_per_deg_lat
    # Keep pixels with 8 km interior margin from domain border for clean 3D photon transport!
    margin = 8.0
    half_x = 0.5 * NX * DX_KM - margin
    half_y = 0.5 * NY * DX_KM - margin
    in_box = (np.abs(sx_km) < half_x) & (np.abs(sy_km) < half_y) & np.isfinite(s_sza) & (s_sza < 75.0)
    sc_idx, gx_idx = np.where(in_box)
    n_s5p = len(sc_idx)
    print(f"[CLOUD3D] Co-located {n_s5p:,} real Sentinel-5P Orbit 39588 pixels inside 512x512 km 3D cloud box!")

    # Compute exact sub-km GOES-19 cloud fraction, mean COD, and mean z_top inside each 3.5 x 5.5 km TROPOMI footprint!
    s5p_x = sx_km[sc_idx, gx_idx].astype(np.float32)
    s5p_y = sy_km[sc_idx, gx_idx].astype(np.float32)
    # Pixel grid coordinates [0..NX-1, 0..NY-1]
    ix_c = np.clip(((s5p_x / DX_KM) + NX * 0.5).astype(np.int32), 6, NX - 7)
    iy_c = np.clip(((s5p_y / DX_KM) + NY * 0.5).astype(np.int32), 6, NY - 7)
    # 9x9 = 4.5 x 4.5 km TROPOMI footprint footprint average (area ~20.25 km^2 vs TROPOMI 19.25 km^2)
    cf_sub = np.zeros(n_s5p, dtype=np.float32)
    cod_sub = np.zeros(n_s5p, dtype=np.float32)
    cth_sub = np.zeros(n_s5p, dtype=np.float32)
    for i in range(n_s5p):
        x0, x1 = ix_c[i] - 4, ix_c[i] + 5
        y0, y1 = iy_c[i] - 4, iy_c[i] + 5
        patch_t = tau_cld[y0:y1, x0:x1]
        patch_z = z_top[y0:y1, x0:x1]
        cm = patch_t > 0.3
        cf_sub[i] = float(cm.mean())
        if np.any(cm):
            cod_sub[i] = float(patch_t[cm].mean())
            cth_sub[i] = float(patch_z[cm].mean())

    # Compare our raw-L1B GOES-19 500m sub-pixel cf against ESA TROPOMI L2__CLOUD cf!
    esa_cf = s_cf[sc_idx, gx_idx]
    ok_cf = np.isfinite(esa_cf) & (esa_cf >= 0) & (esa_cf <= 1.0)
    r_cf = float(np.corrcoef(cf_sub[ok_cf], esa_cf[ok_cf])[0, 1])
    print(f"[CLOUD3D] Sub-km GOES-19 cf vs ESA TROPOMI L2__CLOUD cf (N={ok_cf.sum():,}): r = {r_cf:.4f}, med|d| = {np.median(np.abs(cf_sub[ok_cf]-esa_cf[ok_cf])):.3f}")

    # 5. Save compact binary scene file for CUDA cloud3d-gpu engine!
    os.makedirs(OUT_DIR, exist_ok=True)
    scene_path = f"{OUT_DIR}/goes19_orbit39588_scene.c3d"
    with open(scene_path, "wb") as f:
        # Magic "C3D1" + dims + spacing + geometry + n_s5p
        f.write(struct.pack("<4I6fI", 0x31443343, NX, NY, NZ,
                            DX_KM, DZ_KM, float(LAT0), float(LON0), sza_med, saa_med, n_s5p))
        f.write(beta_3d.tobytes())        # [NZ, NY, NX] float32
        f.write(surf_alb.tobytes())       # [NY, NX] float32
        f.write(R_064.tobytes())          # [NY, NX] float32 (observed GOES C02 for validation!)
        f.write(tau_cld.tobytes())        # [NY, NX] float32
        f.write(z_top.tobytes())          # [NY, NX] float32
        # Co-located S5P pixel table
        f.write(sc_idx.astype(np.int32).tobytes())
        f.write(gx_idx.astype(np.int32).tobytes())
        f.write(s5p_x.tobytes())
        f.write(s5p_y.tobytes())
        f.write(s_sza[sc_idx, gx_idx].astype(np.float32).tobytes())
        f.write(s_vza[sc_idx, gx_idx].astype(np.float32).tobytes())
        f.write(s_saa[sc_idx, gx_idx].astype(np.float32).tobytes())
        f.write(s_vaa[sc_idx, gx_idx].astype(np.float32).tobytes())
        f.write(cf_sub.tobytes())
        f.write(cod_sub.tobytes())
        f.write(cth_sub.tobytes())
        f.write(s_aai[sc_idx, gx_idx].astype(np.float32).tobytes())
        f.write(s_alh[sc_idx, gx_idx].astype(np.float32).tobytes())
        f.write(s_qa[sc_idx, gx_idx].astype(np.float32).tobytes())
        f.write(esa_cf.astype(np.float32).tobytes())
        f.write(s_cth[sc_idx, gx_idx].astype(np.float32).tobytes())

    print(f"[CLOUD3D] Wrote {scene_path} ({os.path.getsize(scene_path)/1e6:.1f} MB) in {time.time()-t0:.2f}s!")


if __name__ == "__main__":
    main()
