#!/usr/bin/env python3
"""
Run and evaluate controlled A/B experiments of wiring cloud3d-gpu (.c3dc)
directly into disamar-swath-gpu on real Sentinel-5P Orbit 39588
(2025-06-03 18:32 UTC, Great Lakes / Southern Ontario 512x512 km domain).

Tests BOTH:
  A) Clear-Sky ALH retrieval (3,130+ pixels inside the 512x512 km GOES-19 domain)
     comparing gain=0.0 (baseline 1D) vs gain=0.5 & 1.0 (3D Cloud RT corrected),
     stratified by Calm-1D, 3D Brightening (dR >= +0.006), Strong 3D (|dR| >= 0.010),
     and 3D Shadow (dR <= -0.004) against KNMI L2__AER_LH.
  B) Broken-Cloud Bi-Layer AAC (C4-IPA: O2-A + O2-B + UV + --fit-cf 1 --fit-uv-ssa 1)
     comparing gain=0.0 vs gain=0.5 & 1.0, stratified by Calm-1D vs Strong-3D
     (|dR_cont| > 0.030), measuring med chi2, cloud height vs ESA L2__CLOUD, and z_aer.
"""
import json
import os
import struct
import subprocess
import time
import h5py
import numpy as np

BIN = "/home/suzunik/disamar-gpu/swath_v2/bin/disamar-swath-gpu"
SWATH_DIR = "/home/suzunik/disamar-gpu/swath_v2"
ORB_DIR = "/home/suzunik/disamar-gpu/data/orbits"
C3DC = "/home/suzunik/cloud3d-gpu/out/orbit39588_cloud3d_corr.c3dc"
OUT_DIR = "/home/suzunik/cloud3d-gpu/out/ab_orbit39588"

L1B_B6 = f"{ORB_DIR}/S5P_OFFL_L1B_RA_BD6_20250603T173744_20250603T191914_39588_03_020101_20250603T210555.nc"
L1B_B5 = f"{ORB_DIR}/S5P_OFFL_L1B_RA_BD5_20250603T173744_20250603T191914_39588_03_020101_20250603T210555.nc"
L2_ALH = f"{ORB_DIR}/S5P_OFFL_L2__AER_LH_20250603T173744_20250603T191914_39588_03_020800_20250605T094719.nc"
L2_CLD = f"{ORB_DIR}/S5P_OFFL_L2__CLOUD__20250603T173744_20250603T191914_39588_03_020701_20250605T091618.nc"
MET    = f"{SWATH_DIR}/data/orbit39588_met_20250603T18Z.metbin"
UV_BIN = f"{SWATH_DIR}/cache/orbit39588_uv5.bin"


def load_c3dc(path):
    with open(path, "rb") as f:
        magic, ver, n = struct.unpack("<3I", f.read(12))
        assert magic == 0x43443343 and ver in (1, 2)
        sc  = np.frombuffer(f.read(n * 4), dtype=np.int32)
        gx  = np.frombuffer(f.read(n * 4), dtype=np.int32)
        cf  = np.frombuffer(f.read(n * 4), dtype=np.float32)
        cod = np.frombuffer(f.read(n * 4), dtype=np.float32)
        cth = np.frombuffer(f.read(n * 4), dtype=np.float32)
        r3c = np.frombuffer(f.read(n * 4), dtype=np.float32)
        r1c = np.frombuffer(f.read(n * 4), dtype=np.float32)
        r3o = np.frombuffer(f.read(n * 4), dtype=np.float32)
        r1o = np.frombuffer(f.read(n * 4), dtype=np.float32)
        out = {
            "ver": ver, "sc": sc, "gx": gx, "cf": cf, "cod": cod, "cth": cth,
            "dR_c": r3c - r1c, "dR_o": r3o - r1o,
            "r3c": r3c, "r1c": r1c, "r3o": r3o, "r1o": r1o,
        }
        if ver == 2:
            b5_3c = np.frombuffer(f.read(n * 4), dtype=np.float32)
            b5_1c = np.frombuffer(f.read(n * 4), dtype=np.float32)
            b5_3o = np.frombuffer(f.read(n * 4), dtype=np.float32)
            b5_1o = np.frombuffer(f.read(n * 4), dtype=np.float32)
            u354_3 = np.frombuffer(f.read(n * 4), dtype=np.float32)
            u354_1 = np.frombuffer(f.read(n * 4), dtype=np.float32)
            u388_3 = np.frombuffer(f.read(n * 4), dtype=np.float32)
            u388_1 = np.frombuffer(f.read(n * 4), dtype=np.float32)
            out["dR_b5c"] = b5_3c - b5_1c
            out["dR_b5o"] = b5_3o - b5_1o
            out["dR_u354"] = u354_3 - u354_1
            out["dR_u388"] = u388_3 - u388_1
    return out


def run_cmd(cmd, tag):
    t0 = time.time()
    res = subprocess.run(cmd, cwd=SWATH_DIR, capture_output=True, text=True)
    dt = time.time() - t0
    if res.returncode != 0:
        print(f"[ERR] {tag} failed ({res.returncode}):\n{res.stderr}\n{res.stdout}")
        raise RuntimeError(f"{tag} failed")
    for ln in res.stdout.splitlines():
        if any(k in ln for k in ("[CLOUD3D]", "[DISAMAR-ORBIT-GPU]", "[S5P-HDF5]")):
            print(f"  [{tag}] {ln}")
    print(f"  [{tag}] wall={dt:.2f}s")
    return dt


def read_nc(path, is_bilayer=False):
    with h5py.File(path, "r") as f:
        p = f["PRODUCT"]
        d = p["SUPPORT_DATA"]["DETAILED_RESULTS"]
        fill = 9.9692099683868690e+36
        def rd(grp, name):
            a = grp[name][0].astype(np.float64)
            a[np.abs(a) > 1e30] = np.nan
            return a
        out = {
            "alh_km":   rd(p, "aerosol_mid_height") / 1000.0,
            "aod":      rd(p, "aerosol_optical_thickness"),
            "chi2":     rd(d, "chi_square"),
            "alb":      rd(d, "surface_albedo_758nm"),
            "knmi_km":  rd(d, "reference_knmi_alh") / 1000.0,
            "dfs":      rd(d, "degrees_of_freedom"),
        }
        if is_bilayer and "cloud_mid_height" in d:
            out["cldh_km"] = rd(d, "cloud_mid_height") / 1000.0
            out["cod"]     = rd(d, "cloud_optical_thickness")
            if "cloud_fraction" in d:
                out["cf"] = rd(d, "cloud_fraction")
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    c3 = load_c3dc(C3DC)

    # Load ESA L2__CLOUD cloud height (UVN 450 -> NIR 448 slice [:, 2:450]) for independent cloudy check
    with h5py.File(L2_CLD, "r") as fc:
        esa_cth_km = fc["PRODUCT/cloud_top_height"][0][:, 2:450].astype(np.float64) / 1000.0
        esa_cth_km[esa_cth_km > 1e10] = np.nan
        esa_cf = fc["PRODUCT/cloud_fraction"][0][:, 2:450].astype(np.float64)
        esa_cf[esa_cf > 1e10] = np.nan
    n_scan, n_gpx = esa_cth_km.shape
    dR_c_grid = np.full((n_scan, n_gpx), np.nan, dtype=np.float32)
    dR_o_grid = np.full((n_scan, n_gpx), np.nan, dtype=np.float32)
    cf_grid   = np.full((n_scan, n_gpx), np.nan, dtype=np.float32)
    dR_c_grid[c3["sc"], c3["gx"]] = c3["dR_c"]
    dR_o_grid[c3["sc"], c3["gx"]] = c3["dR_o"]
    cf_grid[c3["sc"], c3["gx"]]   = c3["cf"]

    print("=" * 78)
    print("EXPERIMENT A: CLEAR-SKY ALH (Great Lakes 512x512 km box, --cloud3d-crop 1)")
    print("=" * 78)
    clear_runs = {}
    for g in (0.0, 0.5, 1.0):
        tag = f"clr_g{int(round(g*10)):02d}"
        nc_p = f"{OUT_DIR}/{tag}.nc"
        cmd = [
            BIN, "--l1b", L1B_B6, "--l2", L2_ALH, "--met", MET,
            "--cloud3d", C3DC, "--cloud3d-crop", "1", "--cloud3d-gain", f"{g:.2f}",
            "--nc-out", nc_p, "--mode", "warp6", "--write-spectra", "0"
        ]
        run_cmd(cmd, tag)
        clear_runs[g] = read_nc(nc_p, is_bilayer=False)

    # Evaluate Clear-Sky across regimes on identical matched valid pixel mask
    m_all = np.isfinite(clear_runs[0.0]["alh_km"]) & np.isfinite(clear_runs[0.0]["knmi_km"]) & np.isfinite(dR_c_grid)
    for g in (0.5, 1.0):
        m_all &= np.isfinite(clear_runs[g]["alh_km"])

    regimes_clr = [
        ("All Clear-Sky",         m_all),
        ("Calm 1D (|dR|<0.004)",  m_all & (np.abs(dR_c_grid) < 0.004)),
        ("3D Bright (dR>=+0.006)",m_all & (dR_c_grid >= 0.006)),
        ("Strong 3D (|dR|>=0.01)",m_all & (np.abs(dR_c_grid) >= 0.010)),
        ("3D Shadow (dR<=-0.004)",m_all & (dR_c_grid <= -0.004)),
    ]
    print("\n--- Clear-Sky ALH A/B Summary (vs KNMI L2__AER_LH) ---")
    clr_summary = {}
    for name, mask in regimes_clr:
        n = int(mask.sum())
        print(f"\n  Regime: {name} (N={n})")
        clr_summary[name] = {"N": n}
        for g in (0.0, 0.5, 1.0):
            r = clear_runs[g]
            err = r["alh_km"][mask] - r["knmi_km"][mask]
            mae = float(np.median(np.abs(err)))
            bias = float(np.median(err))
            chi2 = float(np.median(r["chi2"][mask]))
            corr = float(np.corrcoef(r["alh_km"][mask], r["knmi_km"][mask])[0, 1]) if n > 5 else np.nan
            clr_summary[name][f"g{g:.1f}"] = {"med_abs_err": mae, "bias": bias, "med_chi2": chi2, "r": corr}
            print(f"    gain={g:.1f}: med|dALH|={mae:.3f} km | bias={bias:+.3f} km | med chi2={chi2:6.2f} | r={corr:.4f}")

    print("\n" + "=" * 78)
    print("EXPERIMENT B: BROKEN-CLOUD BI-LAYER AAC (C4-IPA: O2-A + O2-B + UV + fit-cf)")
    print("=" * 78)
    bl_runs = {}
    for g in (0.0, 0.5, 1.0):
        tag = f"bl_g{int(round(g*10)):02d}"
        nc_p = f"{OUT_DIR}/{tag}.nc"
        cmd = [
            BIN, "--l1b", L1B_B6, "--l1b-b5", L1B_B5, "--cloud", L2_CLD, "--met", MET,
            "--uv-bin", UV_BIN, "--bilayer", "1", "--fit-cf", "1", "--fit-uv-ssa", "1",
            "--aai-min", "-10",
            "--phase", "mie_smoke", "--angstrom", "1.5", "--uv-aae", "1.4",
            "--cloud3d", C3DC, "--cloud3d-crop", "1", "--cloud3d-gain", f"{g:.2f}",
            "--nc-out", nc_p, "--mode", "warp6", "--write-spectra", "0"
        ]
        run_cmd(cmd, tag)
        bl_runs[g] = read_nc(nc_p, is_bilayer=True)

    mb_all = np.isfinite(bl_runs[0.0]["chi2"]) & np.isfinite(dR_c_grid)
    for g in (0.5, 1.0):
        mb_all &= np.isfinite(bl_runs[g]["chi2"])

    regimes_bl = [
        ("All Cloudy AAC",           mb_all),
        ("Calm 1D (|dR|<0.015)",     mb_all & (np.abs(dR_c_grid) < 0.015)),
        ("Moderate 3D (0.015..0.03)",mb_all & (np.abs(dR_c_grid) >= 0.015) & (np.abs(dR_c_grid) <= 0.030)),
        ("Strong 3D (|dR|>0.030)",   mb_all & (np.abs(dR_c_grid) > 0.030)),
        ("3D Shadow (dR<-0.025)",    mb_all & (dR_c_grid < -0.025)),
        ("3D Bright (dR>+0.025)",    mb_all & (dR_c_grid > 0.025)),
    ]
    print("\n--- Broken-Cloud Bi-Layer AAC (C4-IPA) A/B Summary ---")
    bl_summary = {}
    for name, mask in regimes_bl:
        n = int(mask.sum())
        print(f"\n  Regime: {name} (N={n})")
        bl_summary[name] = {"N": n}
        for g in (0.0, 0.5, 1.0):
            r = bl_runs[g]
            chi2 = float(np.median(r["chi2"][mask]))
            zaer = float(np.median(r["alh_km"][mask]))
            zcld = float(np.median(r["cldh_km"][mask]))
            ok_c = mask & np.isfinite(esa_cth_km) & np.isfinite(r["cldh_km"])
            cth_mae = float(np.median(np.abs(r["cldh_km"][ok_c] - esa_cth_km[ok_c]))) if ok_c.sum() > 3 else np.nan
            cth_r   = float(np.corrcoef(r["cldh_km"][ok_c], esa_cth_km[ok_c])[0, 1]) if ok_c.sum() > 5 else np.nan
            bl_summary[name][f"g{g:.1f}"] = {
                "med_chi2": chi2, "med_zaer": zaer, "med_zcld": zcld,
                "cth_mae": cth_mae, "cth_r": cth_r
            }
            print(f"    gain={g:.1f}: med chi2={chi2:6.2f} | med z_aer={zaer:.2f} km | med z_cld={zcld:.2f} km | CTH MAE={cth_mae:.2f} km (r={cth_r:.3f})")

    print("\n" + "=" * 78)
    print("EXPERIMENT C: BAND-6 O2-A BI-LAYER AAC (Pure Band-6, apples-to-apples 3D hook)")
    print("=" * 78)
    b6_runs = {}
    for g in (0.0, 0.5, 1.0):
        tag = f"b6bl_g{int(round(g*10)):02d}"
        nc_p = f"{OUT_DIR}/{tag}.nc"
        cmd = [
            BIN, "--l1b", L1B_B6, "--cloud", L2_CLD, "--met", MET,
            "--bilayer", "1", "--aai-min", "-10",
            "--phase", "mie_smoke",
            "--cloud3d", C3DC, "--cloud3d-crop", "1", "--cloud3d-gain", f"{g:.2f}",
            "--nc-out", nc_p, "--mode", "warp6", "--write-spectra", "0"
        ]
        run_cmd(cmd, tag)
        b6_runs[g] = read_nc(nc_p, is_bilayer=True)

    m6_all = np.isfinite(b6_runs[0.0]["chi2"]) & np.isfinite(dR_c_grid)
    for g in (0.5, 1.0):
        m6_all &= np.isfinite(b6_runs[g]["chi2"])

    regimes_b6 = [
        ("All Cloudy O2-A",          m6_all),
        ("Calm 1D (|dR|<0.015)",     m6_all & (np.abs(dR_c_grid) < 0.015)),
        ("Strong 3D (|dR|>0.030)",   m6_all & (np.abs(dR_c_grid) > 0.030)),
        ("3D Shadow (dR<-0.025)",    m6_all & (dR_c_grid < -0.025)),
        ("3D Bright (dR>+0.025)",    m6_all & (dR_c_grid > 0.025)),
    ]
    print("\n--- Band-6 O2-A Bi-Layer A/B Summary ---")
    b6_summary = {}
    for name, mask in regimes_b6:
        n = int(mask.sum())
        print(f"\n  Regime: {name} (N={n})")
        b6_summary[name] = {"N": n}
        for g in (0.0, 0.5, 1.0):
            r = b6_runs[g]
            chi2 = float(np.median(r["chi2"][mask]))
            zcld = float(np.median(r["cldh_km"][mask]))
            ok_c = mask & np.isfinite(esa_cth_km) & np.isfinite(r["cldh_km"])
            cth_mae = float(np.median(np.abs(r["cldh_km"][ok_c] - esa_cth_km[ok_c]))) if ok_c.sum() > 3 else np.nan
            cth_r   = float(np.corrcoef(r["cldh_km"][ok_c], esa_cth_km[ok_c])[0, 1]) if ok_c.sum() > 5 else np.nan
            b6_summary[name][f"g{g:.1f}"] = {"med_chi2": chi2, "med_zcld": zcld, "cth_mae": cth_mae, "cth_r": cth_r}
            print(f"    gain={g:.1f}: med chi2={chi2:6.2f} | med z_cld={zcld:.2f} km | CTH MAE={cth_mae:.2f} km (r={cth_r:.3f})")

    out_json = "/home/suzunik/cloud3d-gpu/out/orbit39588_ab_results.json"
    with open(out_json, "w") as f:
        json.dump({"clear": clr_summary, "bilayer": bl_summary, "bilayer_o2a": b6_summary}, f, indent=2)
    print(f"\n[SAVED] Full A/B results written to {out_json}")


if __name__ == "__main__":
    main()
