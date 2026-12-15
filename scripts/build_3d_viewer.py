#!/usr/bin/env python3
"""
Build a standalone, zero-dependency WebGL2 Interactive 3D Volumetric Cloud Viewer
(web/cloud3d_viewer.html) embedding our real GOES-19 500m Great Lakes 3D cloud volume
(2025-06-03 18:32 UTC, co-located with Sentinel-5P Orbit 39588).

Features:
  - Real 256 x 256 x 32 3D cloud extinction texture (WebGL2 sampler3D)
  - Real-time draggable split-screen wipe:
      LEFT:  1D Plane-Parallel (IPA) — what operational satellite retrievals assume
      RIGHT: True 3D Photon Transport — real 3D cloud shadows & sunlit cloud walls
  - Live Sun Elevation & Azimuth sliders + 3D−1D Difference (ΔR_3D) heatmap mode
  - Orbit / Zoom / Pan camera + presets + vertical exaggeration control
"""
import base64
import os
import struct
import zlib
import numpy as np

SCENE_PATH = "/home/suzunik/cloud3d-gpu/out/goes19_orbit39588_scene.c3d"
OUT_HTML   = "/home/suzunik/cloud3d-gpu/web/cloud3d_viewer.html"


def load_and_downsample(scene_path):
    with open(scene_path, "rb") as f:
        hdr = struct.unpack("<4I6fI", f.read(44))
        magic, nx, ny, nz = hdr[:4]
        dx_km, dz_km, lat0, lon0, sza_med, saa_med = hdr[4:10]
        assert magic == 0x31443343, f"Bad magic {hex(magic)}"
        beta = np.frombuffer(f.read(nx * ny * nz * 4), dtype=np.float32).reshape(nz, ny, nx)
        surf_alb = np.frombuffer(f.read(ny * nx * 4), dtype=np.float32).reshape(ny, nx)

    # Downsample 1024x1024x64 -> 256x256x32 via 2x4x4 block average (preserves thin tops & dense cores)
    vx, vy, vz = 256, 256, 32
    b_ds = beta.reshape(vz, 2, vy, 4, vx, 4).mean(axis=(1, 3, 5))
    # Preserve sharp cumulus edges by blending 70% mean + 30% max vertically? No, keep physically honest mean
    # and encode log1p(beta * 1.5) into uint8 [0..255] with max_enc = log1p(22 * 1.5)
    b_max = float(np.max(b_ds))
    scale = 1.5
    enc_max = float(np.log1p(b_max * scale))
    vol_u8 = np.clip(np.round(np.log1p(np.maximum(0.0, b_ds) * scale) / enc_max * 255.0), 0, 255).astype(np.uint8)

    # Downsample surface albedo 1024x1024 -> 256x256
    alb_ds = surf_alb.reshape(vy, 4, vx, 4).mean(axis=(1, 3))
    alb_u8 = np.clip(np.round(alb_ds * 255.0 / 0.35), 0, 255).astype(np.uint8)

    # Precompute 1D column optical depth map (tau_col = sum_z beta * dz) for exact 1D IPA mode!
    # dz for downsampled 32 levels = 0.5 km (total 16 km)
    dz_ds = dz_km * 2.0
    tau_col = (b_ds.sum(axis=0) * dz_ds).astype(np.float32)  # [vy, vx]
    # Also compute cumulative optical depth from top for fast exact 1D IPA shading at any height!
    # We'll pack [alb_u8, tau_u8] as RG8 2D texture, and compute vertical tau from top directly in shader.
    vol_z = zlib.compress(vol_u8.tobytes(), level=9)
    alb_z = zlib.compress(alb_u8.tobytes(), level=9)
    print(f"[VIEWER] Volume {vx}x{vy}x{vz}: raw={vol_u8.nbytes/1e3:.0f} KB -> zlib={len(vol_z)/1e3:.1f} KB (max beta={b_max:.2f} km^-1)")
    print(f"[VIEWER] Albedo {vx}x{vy}: raw={alb_u8.nbytes/1e3:.0f} KB -> zlib={len(alb_z)/1e3:.1f} KB")
    return {
        "vx": vx, "vy": vy, "vz": vz,
        "b_max": b_max, "enc_max": enc_max, "scale": scale,
        "sza_med": sza_med, "saa_med": saa_med,
        "lat0": lat0, "lon0": lon0,
        "vol_b64": base64.b64encode(vol_z).decode("ascii"),
        "alb_b64": base64.b64encode(alb_z).decode("ascii"),
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>cloud3d-gpu — Real GOES-19 3D Volumetric Cloud Radiative Transfer</title>
<style>
  :root {
    --bg: #070b14;
    --panel: rgba(12, 18, 30, 0.86);
    --border: rgba(120, 170, 255, 0.22);
    --accent: #38bdf8;
    --warn: #fb923c;
    --text: #e2e8f0;
    --muted: #94a3b8;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { width: 100%; height: 100%; overflow: hidden; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  #glCanvas { position: fixed; inset: 0; width: 100%; height: 100%; display: block; cursor: grab; }
  #glCanvas:active { cursor: grabbing; }

  /* Split wipe divider */
  #wipeLine {
    position: fixed; top: 0; bottom: 0; left: 50%; width: 2px;
    background: rgba(255,255,255,0.85);
    box-shadow: 0 0 14px rgba(56,189,248,0.8);
    pointer-events: none; z-index: 10;
  }
  #wipeHandle {
    position: fixed; top: 50%; left: 50%; transform: translate(-50%, -50%);
    width: 44px; height: 44px; border-radius: 50%;
    background: rgba(15, 23, 42, 0.92); border: 2px solid #38bdf8;
    color: #fff; font-size: 14px; font-weight: 700;
    display: flex; align-items: center; justify-content: center;
    cursor: ew-resize; user-select: none; z-index: 12;
    box-shadow: 0 4px 20px rgba(0,0,0,0.6), 0 0 12px rgba(56,189,248,0.5);
  }
  #wipeHandle:hover { background: #0284c7; }

  .sideBadge {
    position: fixed; top: 16px; z-index: 11; padding: 8px 14px; border-radius: 8px;
    background: var(--panel); border: 1px solid var(--border); backdrop-filter: blur(8px);
    pointer-events: none; max-width: 310px;
  }
  #badgeLeft  { left: 16px; border-left: 3px solid #f59e0b; }
  #badgeRight { right: 320px; border-right: 3px solid #38bdf8; text-align: right; }
  .sideBadge h3 { font-size: 13px; font-weight: 700; letter-spacing: 0.02em; margin-bottom: 2px; }
  .sideBadge p  { font-size: 11px; color: var(--muted); line-height: 1.35; }

  /* Control sidebar */
  #panel {
    position: fixed; top: 16px; right: 16px; width: 288px; max-height: calc(100vh - 32px);
    overflow-y: auto; z-index: 15; padding: 14px 16px; border-radius: 12px;
    background: var(--panel); border: 1px solid var(--border); backdrop-filter: blur(12px);
    box-shadow: 0 12px 40px rgba(0,0,0,0.55);
  }
  #panel h1 { font-size: 15px; font-weight: 700; color: #f8fafc; margin-bottom: 2px; }
  #panel .sub { font-size: 11px; color: var(--muted); margin-bottom: 12px; line-height: 1.35; }
  .sec { margin-bottom: 12px; padding-top: 10px; border-top: 1px solid rgba(148,163,184,0.16); }
  .secTitle { font-size: 10px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--accent); font-weight: 700; margin-bottom: 8px; }
  .row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; font-size: 12px; }
  .val { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: #7dd3fc; }
  input[type="range"] { width: 100%; accent-color: #38bdf8; margin-bottom: 8px; cursor: pointer; }

  .btnGrid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 6px; }
  button {
    background: rgba(30, 41, 59, 0.9); border: 1px solid rgba(148, 163, 184, 0.25);
    color: var(--text); padding: 6px 8px; border-radius: 6px; font-size: 11px; font-weight: 600;
    cursor: pointer; transition: all 0.15s;
  }
  button:hover { background: rgba(56, 189, 248, 0.2); border-color: #38bdf8; }
  button.active { background: #0284c7; border-color: #38bdf8; color: #fff; }

  .legendBar {
    height: 10px; border-radius: 4px; margin: 6px 0 3px;
    background: linear-gradient(90deg, #0ea5e9 0%, #1e293b 50%, #f97316 100%);
    border: 1px solid rgba(255,255,255,0.18);
  }
  .legendLbl { display: flex; justify-content: space-between; font-size: 10px; color: var(--muted); }

  #hudBottom {
    position: fixed; left: 16px; bottom: 14px; z-index: 11;
    padding: 7px 12px; border-radius: 8px; background: var(--panel);
    border: 1px solid var(--border); font-size: 11px; color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  #hudBottom span { color: #f8fafc; font-weight: 600; }
  #loading {
    position: fixed; inset: 0; background: var(--bg); z-index: 50;
    display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px;
  }
  #loading .spin { width: 34px; height: 34px; border: 3px solid rgba(56,189,248,0.2); border-top-color: #38bdf8; border-radius: 50%; animation: sp 0.8s linear infinite; }
  @keyframes sp { to { transform: rotate(360deg); } }
</style>
</head>
<body>
<div id="loading">
  <div class="spin"></div>
  <div style="font-size:13px;color:#cbd5e1;">Decompressing real GOES-19 512×512×16 km 3D cloud volume…</div>
</div>

<canvas id="glCanvas"></canvas>
<div id="wipeLine"></div>
<div id="wipeHandle" title="Drag left/right to compare 1D IPA vs True 3D">◀▶</div>

<div class="sideBadge" id="badgeLeft">
  <h3 style="color:#fbbf24;">1D Plane-Parallel (Satellite IPA)</h3>
  <p>Each column shaded in isolation — <b>zero 3D shadows</b>, zero sunlit cloud walls. What operational 1D satellite retrievals assume.</p>
</div>
<div class="sideBadge" id="badgeRight">
  <h3 style="color:#38bdf8;">True 3D Volumetric Photon Transport</h3>
  <p>Real 3D ray-marched solar extinction across towering cumulus walls — <b>real 3D cloud shadows &amp; side-illumination</b>.</p>
</div>

<div id="panel">
  <h1>cloud3d-gpu Viewer</h1>
  <div class="sub">Real GOES-19 ABI 500 m clouds over Lake Huron / Michigan / Southern Ontario (2025-06-03 18:32 UTC, Sentinel-5P Orbit 39588)</div>

  <div class="sec">
    <div class="secTitle">Comparison Mode</div>
    <div class="btnGrid">
      <button id="btnSplit" class="active">Split: 1D vs 3D</button>
      <button id="btnDiff">ΔR 3D−1D Heatmap</button>
    </div>
    <div id="diffLegend" style="display:none;">
      <div class="legendBar"></div>
      <div class="legendLbl"><span>3D Cloud Shadow (−)</span><span>0</span><span>3D Sunlit Wall (+)</span></div>
    </div>
  </div>

  <div class="sec">
    <div class="secTitle">Live Sun Geometry (Drag Me!)</div>
    <div class="row"><span>Sun Elevation (90° − SZA)</span><span class="val" id="vElev">24°</span></div>
    <input type="range" id="sElev" min="6" max="80" step="1" value="24" />
    <div class="row"><span>Sun Azimuth</span><span class="val" id="vAz">220°</span></div>
    <input type="range" id="sAz" min="0" max="360" step="1" value="220" />
    <div class="btnGrid">
      <button id="btnSunLow">Low Sun (22°)</button>
      <button id="btnSunReal">Exact Overpass (64.5°)</button>
    </div>
  </div>

  <div class="sec">
    <div class="secTitle">Cloud Structure &amp; Camera</div>
    <div class="row"><span>Vertical Relief Scale</span><span class="val" id="vZScale">3.5×</span></div>
    <input type="range" id="sZScale" min="1.0" max="7.0" step="0.25" value="3.5" />
    <div class="row"><span>Optical Density Boost</span><span class="val" id="vDens">1.0×</span></div>
    <input type="range" id="sDens" min="0.4" max="2.2" step="0.1" value="1.0" />
    <div class="btnGrid">
      <button id="camOverview">Great Lakes Overview</button>
      <button id="camWalls">Cumulus Cliffs</button>
      <button id="camSat">Satellite Nadir</button>
      <button id="camFront">Shadow Front</button>
    </div>
  </div>

  <div class="sec">
    <div class="secTitle">Controls</div>
    <div style="font-size:11px;color:#94a3b8;line-height:1.45;">
      • <b>Left-drag</b>: Orbit 3D camera<br/>
      • <b>Right-drag / Shift+drag</b>: Pan<br/>
      • <b>Scroll</b>: Zoom in/out<br/>
      • <b>Center Handle (◀▶)</b>: Wipe 1D IPA vs 3D
    </div>
  </div>
</div>

<div id="hudBottom">
  Domain: <span>512×512×16 km</span> | Volume: <span>__VX__×__VY__×__VZ__ real GOES-19</span> | SZA: <span id="hudSza">66.0°</span> | FPS: <span id="hudFps">--</span>
</div>

<script>
const DATA = {
  vx: __VX__, vy: __VY__, vz: __VZ__,
  encMax: __ENC_MAX__, scale: __SCALE__,
  szaReal: __SZA_MED__, saaReal: __SAA_MED__,
  volB64: "__VOL_B64__",
  albB64: "__ALB_B64__"
};

async function decompressB64(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const ds = new DecompressionStream('deflate');
  const writer = ds.writable.getWriter();
  writer.write(bytes);
  writer.close();
  const ab = await new Response(ds.readable).arrayBuffer();
  return new Uint8Array(ab);
}

const VS_SRC = `#version 300 es
precision highp float;
const vec2 POS[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
out vec2 vUv;
void main() {
  vec2 p = POS[gl_VertexID];
  vUv = 0.5 * p + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}`;

const FS_SRC = `#version 300 es
precision highp float;
precision highp sampler3D;

in vec2 vUv;
out vec4 fragColor;

uniform sampler3D uVol;
uniform sampler2D uAlb;
uniform vec2  uRes;
uniform vec3  uCamPos;
uniform vec3  uCamFwd;
uniform vec3  uCamRight;
uniform vec3  uCamUp;
uniform vec3  uSunDir;
uniform float uZScale;
uniform float uDens;
uniform float uWipe;
uniform int   uMode; // 0 = split 1D|3D, 1 = delta heatmap (3D - 1D)
uniform float uEncMax;
uniform float uScale;

// Domain in world units: X,Y in [-1, 1] (512 km), Z in [0, zTop]
float zTopWorld() {
  // Real ratio: 16 km / 256 km = 0.0625, multiplied by visual uZScale
  return 0.0625 * uZScale;
}

float decodeBeta(float enc) {
  if (enc <= 0.002) return 0.0;
  return (exp(enc * uEncMax) - 1.0) / uScale;
}

float sampleBeta(vec3 p) {
  float zt = zTopWorld();
  if (p.x < -1.0 || p.x > 1.0 || p.y < -1.0 || p.y > 1.0 || p.z < 0.0 || p.z > zt) return 0.0;
  vec3 uvw = vec3(p.x * 0.5 + 0.5, p.y * 0.5 + 0.5, p.z / zt);
  float enc = texture(uVol, uvw).r;
  return decodeBeta(enc) * uDens;
}

// Ray-box intersection against [-1,-1,0]..[1,1,zTop]
vec2 hitBox(vec3 ro, vec3 rd, float zt) {
  vec3 bmin = vec3(-1.0, -1.0, 0.0);
  vec3 bmax = vec3( 1.0,  1.0, zt);
  vec3 invD = 1.0 / (rd + vec3(1e-7));
  vec3 t0 = (bmin - ro) * invD;
  vec3 t1 = (bmax - ro) * invD;
  vec3 tmin = min(t0, t1);
  vec3 tmax = max(t0, t1);
  float tn = max(max(tmin.x, tmin.y), tmin.z);
  float tf = min(min(tmax.x, tmax.y), tmax.z);
  return vec2(max(tn, 0.0), tf);
}

// Henyey-Greenstein phase (dual-lobe for crisp silver lining + broad cloud scatter)
float hgPhase(float mu, float g) {
  float g2 = g * g;
  return (1.0 - g2) / (4.0 * 3.14159265 * pow(max(0.05, 1.0 + g2 - 2.0 * g * mu), 1.5));
}

// True 3D solar optical depth march along exact physical sun ray in scaled world space
float traceSunTau3D(vec3 pos, float zt) {
  float tau = 0.0;
  float kmPerW_xy = 256.0;
  float kmPerW_z  = 16.0 / zt;
  // Map physical sun direction (sx, sy, sz) into vertically exaggerated world space so shadow length in km is EXACT!
  vec3 sunW = normalize(vec3(uSunDir.x, uSunDir.y, uSunDir.z * uZScale));
  float dsW = 0.008;
  float t = 0.004;
  for (int i = 0; i < 32; i++) {
    vec3 q = pos + sunW * t;
    if (q.z >= zt || q.x < -1.0 || q.x > 1.0 || q.y < -1.0 || q.y > 1.0) break;
    float b = sampleBeta(q);
    if (b > 0.001) {
      vec3 dStep = sunW * dsW;
      float dsKm = length(vec3(dStep.x * kmPerW_xy, dStep.y * kmPerW_xy, dStep.z * kmPerW_z));
      tau += b * dsKm;
      if (tau > 8.0) break;
    }
    t += dsW;
    dsW *= 1.10;
  }
  return tau;
}

// Exact 1D IPA solar optical depth: integrates ONLY straight up in the same (x,y) column, divided by cos(SZA)!
float traceSunTau1D(vec3 pos, float zt) {
  float mu0 = max(0.10, uSunDir.z);
  float tauZ = 0.0;
  float z = pos.z;
  float dzW = (zt - pos.z) / 14.0;
  float dzKm = dzW * (16.0 / zt);
  for (int i = 0; i < 14; i++) {
    float b = sampleBeta(vec3(pos.x, pos.y, z + 0.5 * dzW));
    tauZ += b * dzKm;
    z += dzW;
  }
  return tauZ / mu0;
}

vec3 shadeScene(vec3 ro, vec3 rd, bool use3D) {
  float zt = zTopWorld();
  float muSun = dot(rd, uSunDir);
  // Sky backdrop with Rayleigh gradient + solar aureole
  float elev = clamp(rd.z, -0.2, 1.0);
  vec3 skyCol = mix(vec3(0.45, 0.62, 0.82), vec3(0.06, 0.14, 0.32), pow(max(0.0, elev), 0.55));
  skyCol += vec3(1.0, 0.92, 0.78) * pow(max(0.0, muSun), 48.0) * 0.85;
  skyCol += vec3(0.95, 0.82, 0.65) * pow(max(0.0, muSun), 6.0) * 0.16;

  vec2 box = hitBox(ro, rd, zt);
  if (box.y <= box.x) return skyCol;

  float kmPerW_xy = 256.0;
  float kmPerW_z  = 16.0 / zt;
  vec3 stepDirKm = vec3(rd.x * kmPerW_xy, rd.y * kmPerW_xy, rd.z * kmPerW_z);
  float kmPerUnit = length(stepDirKm);

  float tStart = box.x;
  float tEnd = box.y;
  float span = tEnd - tStart;
  const int N_STEPS = 96;
  float dt = span / float(N_STEPS);

  // Subtle jitter from screen pixel hash to avoid banding
  float h = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  float t = tStart + dt * h;

  float trans = 1.0;
  vec3 accum = vec3(0.0);
  float phase = 0.65 * hgPhase(muSun, 0.72) + 0.35 * hgPhase(muSun, -0.25);
  float mu0 = max(0.08, uSunDir.z);
  vec3 sunCol = mix(vec3(1.0, 0.62, 0.36), vec3(1.0, 0.98, 0.94), smoothstep(0.08, 0.45, mu0));
  vec3 ambTop = vec3(0.42, 0.56, 0.76) * (0.28 + 0.35 * mu0);
  vec3 ambBot = vec3(0.14, 0.19, 0.27);

  for (int i = 0; i < N_STEPS; i++) {
    vec3 p = ro + rd * t;
    float b = sampleBeta(p);
    if (b > 0.002) {
      float dTau = b * dt * kmPerUnit * 0.32;
      float sunTau = use3D ? traceSunTau3D(p, zt) : traceSunTau1D(p, zt);
      // Two-octave Beer-Powder multiple scattering approximation (Wrenninge/Disney)
      float direct = exp(-sunTau * 0.85) + 0.42 * exp(-sunTau * 0.18);
      float zFrac = clamp(p.z / zt, 0.0, 1.0);
      vec3 amb = mix(ambBot, ambTop, zFrac);
      // 3D side-illumination boost when light strikes cloud flank horizontally
      vec3 scat = sunCol * direct * (0.55 + 1.65 * phase) + amb * 0.55;
      float alpha = 1.0 - exp(-dTau);
      accum += trans * scat * alpha;
      trans *= (1.0 - alpha);
      if (trans < 0.015) { trans = 0.0; break; }
    }
    t += dt;
  }

  // Ground plane at z = 0 (Great Lakes water vs land from real GOES-19 surface albedo!)
  if (trans > 0.01 && rd.z < -1e-4) {
    float tG = -ro.z / rd.z;
    vec3 pG = ro + rd * tG;
    if (tG > 0.0 && abs(pG.x) <= 1.0 && abs(pG.y) <= 1.0) {
      vec2 uvG = pG.xy * 0.5 + 0.5;
      float alb = texture(uAlb, uvG).r * 0.35;
      // Classify Great Lakes water (low albedo < 0.068) vs forested/agricultural land
      float isLand = smoothstep(0.055, 0.088, alb);
      vec3 waterCol = vec3(0.03, 0.11, 0.22);
      vec3 landCol  = mix(vec3(0.09, 0.18, 0.11), vec3(0.24, 0.28, 0.17), clamp((alb - 0.07) / 0.16, 0.0, 1.0));
      vec3 surfBase = mix(waterCol, landCol, isLand);

      // Ground illumination: 3D casts real displaced shadows; 1D casts shadow strictly beneath column!
      float gTau = use3D ? traceSunTau3D(vec3(pG.xy, 0.001), zt) : traceSunTau1D(vec3(pG.xy, 0.001), zt);
      float gSun = exp(-gTau * 0.90);
      vec3 gCol = surfBase * (sunCol * gSun * (0.45 + 1.35 * mu0) + vec3(0.18, 0.24, 0.34));
      // Subtle atmospheric distance haze
      float haze = 1.0 - exp(-tG * 0.16);
      gCol = mix(gCol, vec3(0.32, 0.44, 0.62) * (0.35 + 0.65 * mu0), haze * 0.55);
      accum += trans * gCol;
    } else {
      accum += trans * skyCol;
    }
  } else {
    accum += trans * skyCol;
  }
  return accum;
}

void main() {
  vec2 ndc = (gl_FragCoord.xy / uRes) * 2.0 - 1.0;
  float aspect = uRes.x / uRes.y;
  float fov = 0.72;
  vec3 rd = normalize(uCamFwd + ndc.x * aspect * fov * uCamRight + ndc.y * fov * uCamUp);

  vec3 col;
  if (uMode == 1) {
    vec3 c3 = shadeScene(uCamPos, rd, true);
    vec3 c1 = shadeScene(uCamPos, rd, false);
    float l3 = dot(c3, vec3(0.299, 0.587, 0.114));
    float l1 = dot(c1, vec3(0.299, 0.587, 0.114));
    float d = clamp((l3 - l1) * 2.4, -1.0, 1.0);
    // Vivid diverging heatmap over subtle grayscale cloud structure
    vec3 base = vec3(0.14 + 0.42 * l3);
    vec3 posC = vec3(1.00, 0.42, 0.08); // 3D sunlit wall brightening
    vec3 negC = vec3(0.05, 0.72, 1.00); // 3D cloud shadow darkening
    col = mix(base, (d >= 0.0) ? posC : negC, min(0.92, abs(d) * 1.15));
  } else {
    bool isRight = (vUv.x >= uWipe);
    col = shadeScene(uCamPos, rd, isRight);
  }

  // ACES-ish filmic tone mapping + gamma
  col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
  col = pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2));
  fragColor = vec4(col, 1.0);
}`;

function compileShader(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(s));
  }
  return s;
}

async function init() {
  const canvas = document.getElementById('glCanvas');
  const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: false });
  if (!gl) { alert('WebGL2 required'); return; }

  const [volBytes, albBytes] = await Promise.all([
    decompressB64(DATA.volB64),
    decompressB64(DATA.albB64)
  ]);

  const prog = gl.createProgram();
  gl.attachShader(prog, compileShader(gl, gl.VERTEX_SHADER, VS_SRC));
  gl.attachShader(prog, compileShader(gl, gl.FRAGMENT_SHADER, FS_SRC));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(prog));
  }
  gl.useProgram(prog);

  // Upload 3D cloud texture
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  const texVol = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_3D, texVol);
  gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, DATA.vx, DATA.vy, DATA.vz, 0, gl.RED, gl.UNSIGNED_BYTE, volBytes);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);

  // Upload 2D albedo texture
  const texAlb = gl.createTexture();
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, texAlb);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, DATA.vx, DATA.vy, 0, gl.RED, gl.UNSIGNED_BYTE, albBytes);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

  const U = {};
  for (const name of ['uVol','uAlb','uRes','uCamPos','uCamFwd','uCamRight','uCamUp','uSunDir','uZScale','uDens','uWipe','uMode','uEncMax','uScale']) {
    U[name] = gl.getUniformLocation(prog, name);
  }
  gl.uniform1i(U.uVol, 0);
  gl.uniform1i(U.uAlb, 1);
  gl.uniform1f(U.uEncMax, DATA.encMax);
  gl.uniform1f(U.uScale, DATA.scale);

  // State
  const st = {
    yaw: -0.62, pitch: 0.62, dist: 1.55,
    target: [0.05, -0.05, 0.08],
    sunElev: 24, sunAz: 220,
    zScale: 3.5, dens: 1.0,
    wipe: 0.50, mode: 0
  };

  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    canvas.width  = Math.floor(window.innerWidth * dpr);
    canvas.height = Math.floor(window.innerHeight * dpr);
    gl.viewport(0, 0, canvas.width, canvas.height);
  }
  window.addEventListener('resize', resize);
  resize();

  // Camera drag controls
  let dragMode = 0, lx = 0, ly = 0;
  canvas.addEventListener('mousedown', e => {
    dragMode = (e.button === 2 || e.shiftKey) ? 2 : 1;
    lx = e.clientX; ly = e.clientY;
  });
  canvas.addEventListener('contextmenu', e => e.preventDefault());
  window.addEventListener('mouseup', () => { dragMode = 0; wipeDrag = false; });
  window.addEventListener('mousemove', e => {
    if (wipeDrag) {
      st.wipe = Math.max(0.02, Math.min(0.98, e.clientX / window.innerWidth));
      updateWipeUI();
      return;
    }
    if (!dragMode) return;
    const dx = e.clientX - lx, dy = e.clientY - ly;
    lx = e.clientX; ly = e.clientY;
    if (dragMode === 1) {
      st.yaw -= dx * 0.006;
      st.pitch = Math.max(0.10, Math.min(1.52, st.pitch + dy * 0.006));
    } else {
      const sp = 0.0018 * st.dist;
      const rx = -Math.sin(st.yaw), ry = Math.cos(st.yaw);
      const fx = Math.cos(st.yaw), fy = Math.sin(st.yaw);
      st.target[0] = Math.max(-0.9, Math.min(0.9, st.target[0] - (dx * rx - dy * fx) * sp));
      st.target[1] = Math.max(-0.9, Math.min(0.9, st.target[1] - (dx * ry - dy * fy) * sp));
    }
  });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    st.dist = Math.max(0.32, Math.min(3.4, st.dist * Math.exp(e.deltaY * 0.001)));
  }, { passive: false });

  // Split wipe handle
  let wipeDrag = false;
  const wipeLine = document.getElementById('wipeLine');
  const wipeHandle = document.getElementById('wipeHandle');
  wipeHandle.addEventListener('mousedown', e => { e.stopPropagation(); wipeDrag = true; });
  function updateWipeUI() {
    const pct = (st.wipe * 100).toFixed(2) + '%';
    wipeLine.style.left = pct;
    wipeHandle.style.left = pct;
    const show = (st.mode === 0);
    wipeLine.style.display = show ? 'block' : 'none';
    wipeHandle.style.display = show ? 'flex' : 'none';
    document.getElementById('badgeLeft').style.display  = show ? 'block' : 'none';
    document.getElementById('badgeRight').style.display = show ? 'block' : 'none';
  }

  // UI wiring
  const bindSlider = (id, vid, key, fmt) => {
    const el = document.getElementById(id), ve = document.getElementById(vid);
    el.addEventListener('input', () => { st[key] = parseFloat(el.value); ve.textContent = fmt(st[key]); });
    ve.textContent = fmt(st[key]);
  };
  bindSlider('sElev', 'vElev', 'sunElev', v => v.toFixed(0) + '°');
  bindSlider('sAz', 'vAz', 'sunAz', v => v.toFixed(0) + '°');
  bindSlider('sZScale', 'vZScale', 'zScale', v => v.toFixed(2) + '×');
  bindSlider('sDens', 'vDens', 'dens', v => v.toFixed(1) + '×');

  document.getElementById('btnSplit').onclick = () => {
    st.mode = 0;
    document.getElementById('btnSplit').classList.add('active');
    document.getElementById('btnDiff').classList.remove('active');
    document.getElementById('diffLegend').style.display = 'none';
    updateWipeUI();
  };
  document.getElementById('btnDiff').onclick = () => {
    st.mode = 1;
    document.getElementById('btnDiff').classList.add('active');
    document.getElementById('btnSplit').classList.remove('active');
    document.getElementById('diffLegend').style.display = 'block';
    updateWipeUI();
  };
  document.getElementById('btnSunLow').onclick = () => {
    st.sunElev = 22; st.sunAz = 235;
    document.getElementById('sElev').value = 22; document.getElementById('vElev').textContent = '22°';
    document.getElementById('sAz').value = 235;  document.getElementById('vAz').textContent = '235°';
  };
  document.getElementById('btnSunReal').onclick = () => {
    const elev = Math.round(90 - DATA.szaReal);
    const az = Math.round((DATA.saaReal + 360) % 360);
    st.sunElev = elev; st.sunAz = az;
    document.getElementById('sElev').value = elev; document.getElementById('vElev').textContent = elev + '°';
    document.getElementById('sAz').value = az;     document.getElementById('vAz').textContent = az + '°';
  };

  document.getElementById('camOverview').onclick = () => { st.yaw=-0.62; st.pitch=0.62; st.dist=1.55; st.target=[0.05,-0.05,0.08]; };
  document.getElementById('camWalls').onclick    = () => { st.yaw=-2.15; st.pitch=0.28; st.dist=0.78; st.target=[0.12,0.18,0.10]; };
  document.getElementById('camSat').onclick      = () => { st.yaw=-1.57; st.pitch=1.50; st.dist=1.85; st.target=[0.0,0.0,0.05]; };
  document.getElementById('camFront').onclick    = () => { st.yaw=0.85;  st.pitch=0.40; st.dist=1.05; st.target=[-0.15,0.10,0.08]; };

  updateWipeUI();
  document.getElementById('loading').style.display = 'none';

  // Render loop
  let frames = 0, lastFps = performance.now();
  function norm3(v) { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0]/l, v[1]/l, v[2]/l]; }
  function cross3(a, b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }

  function frame(now) {
    frames++;
    if (now - lastFps > 500) {
      document.getElementById('hudFps').textContent = Math.round(frames * 1000 / (now - lastFps));
      frames = 0; lastFps = now;
    }
    document.getElementById('hudSza').textContent = (90 - st.sunElev).toFixed(1) + '°';

    const cp = Math.cos(st.pitch), sp = Math.sin(st.pitch);
    const cy = Math.cos(st.yaw),   sy = Math.sin(st.yaw);
    const camPos = [
      st.target[0] + st.dist * cp * cy,
      st.target[1] + st.dist * cp * sy,
      st.target[2] + st.dist * sp
    ];
    const fwd   = norm3([st.target[0]-camPos[0], st.target[1]-camPos[1], st.target[2]-camPos[2]]);
    const right = norm3(cross3(fwd, [0, 0, 1]));
    const up    = cross3(right, fwd);

    const elR = st.sunElev * Math.PI / 180;
    const azR = st.sunAz * Math.PI / 180;
    const sunDir = [Math.cos(elR) * Math.sin(azR), Math.cos(elR) * Math.cos(azR), Math.sin(elR)];

    gl.uniform2f(U.uRes, canvas.width, canvas.height);
    gl.uniform3fv(U.uCamPos, camPos);
    gl.uniform3fv(U.uCamFwd, fwd);
    gl.uniform3fv(U.uCamRight, right);
    gl.uniform3fv(U.uCamUp, up);
    gl.uniform3fv(U.uSunDir, sunDir);
    gl.uniform1f(U.uZScale, st.zScale);
    gl.uniform1f(U.uDens, st.dens);
    gl.uniform1f(U.uWipe, st.wipe);
    gl.uniform1i(U.uMode, st.mode);

    gl.drawArrays(gl.TRIANGLES, 0, 3);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

init().catch(err => {
  document.getElementById('loading').innerHTML = '<div style="color:#f87171;font-family:monospace;padding:24px;">WebGL2 Error: ' + err.message + '</div>';
  console.error(err);
});
</script>
</body>
</html>
"""


def main():
    d = load_and_downsample(SCENE_PATH)
    html = (
        HTML_TEMPLATE
        .replace("__VX__", str(d["vx"]))
        .replace("__VY__", str(d["vy"]))
        .replace("__VZ__", str(d["vz"]))
        .replace("__ENC_MAX__", f"{d['enc_max']:.6f}")
        .replace("__SCALE__", f"{d['scale']:.4f}")
        .replace("__SZA_MED__", f"{d['sza_med']:.2f}")
        .replace("__SAA_MED__", f"{d['saa_med']:.2f}")
        .replace("__VOL_B64__", d["vol_b64"])
        .replace("__ALB_B64__", d["alb_b64"])
    )
    os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
    with open(OUT_HTML, "w") as f:
        f.write(html)
    print(f"[VIEWER] Wrote self-contained WebGL2 viewer: {OUT_HTML} ({os.path.getsize(OUT_HTML)/1e3:.1f} KB)")


if __name__ == "__main__":
    main()
