#!/usr/bin/env python3
"""Build the offline WebGL2 viewer from the GOES scene. Run after build_3d_cloud_scene.py."""
import base64
import json
from pathlib import Path
import struct
import zlib

import numpy as np
from scipy.ndimage import distance_transform_cdt


ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / 'assets'
SCENE = ROOT / 'out/goes19_orbit39588_scene.c3d'
HTML = ROOT / 'web/cloud3d_viewer.html'


def encode(raw):
    return base64.b64encode(raw).decode('ascii')


def load_scene(path):
    with path.open('rb') as f:
        magic, nx, ny, nz, dx, dz, lat, lon, sza, saa, _ = struct.unpack('<4I6fI', f.read(44))
        if magic != 0x31443343 or (nx, ny, nz) != (1024, 1024, 64):
            raise ValueError('Expected a 1024 × 1024 × 64 C3D scene')
        beta = np.fromfile(f, '<f4', nx * ny * nz).reshape(nz, ny, nx)
        albedo = np.fromfile(f, '<f4', nx * ny).reshape(ny, nx)

    # Average 2x2x2 source cells. Keep 1 km detail and the original 16 km extent.
    w, h, d = nx // 2, ny // 2, nz // 2
    beta = beta.reshape(d, 2, h, 2, w, 2).mean(axis=(1, 3, 5))
    log_beta = np.log1p(1.5 * np.maximum(beta, 0))
    log_max = float(log_beta.max())
    volume = np.rint(log_beta * (255 / max(log_max, 1e-12))).astype('u1')
    # Use the distance to occupied 2×2×2 blocks as a conservative lower bound.
    # Leave one full block plus the shader's filter margin before jumping.
    occupied = volume.reshape(d//2, 2, h//2, 2, w//2, 2).max(axis=(1, 3, 5))
    clearance = distance_transform_cdt(occupied == 0, metric='chessboard')
    clearance = np.clip(clearance * 2 - 2, 0, 24).astype('u1')
    albedo = albedo.reshape(h, 2, w, 2).mean(axis=(1, 3))
    surface = np.clip(np.rint(albedo * 255 / .35), 0, 255).astype('u1')

    # Display-only basemap, independent of the albedo used by the CUDA model.
    # NASA GIBS BlueMarble_ShadedRelief_Bathymetry, EPSG:4326, 1536 x 1536.
    # Natural Earth 1:10m lakes, polygon rings intersecting the scene and its
    # surroundings from github.com/nvkelso/natural-earth-vector (ne_10m_lakes).
    return dict(
        width=w, height=h, layers=d, span=nx * dx, top=nz * dz, lat=lat, lon=lon,
        elevation=round(90 - sza, 2), azimuth=round(saa % 360, 2), logMax=log_max,
        density=encode(zlib.compress(volume.tobytes(), 7)),
        clearance=encode(zlib.compress(clearance.tobytes(), 7)),
        surface=encode(zlib.compress(surface.tobytes(), 7)),
        mapBounds=[-89.4476, 39.89286, -76.5524, 49.10714],
        mapImage=encode((ASSETS / 'great_lakes_blue_marble.jpg').read_bytes()),
        lakes=json.loads((ASSETS / 'great_lakes_rings.json').read_text()),
    )


if __name__ == '__main__':
    scene = load_scene(SCENE)
    template = Path(__file__).with_name('cloud3d_viewer.html.in').read_text(encoding='utf8')
    payload = json.dumps(scene, separators=(',', ':'), allow_nan=False)
    HTML.parent.mkdir(exist_ok=True)
    HTML.write_text(template.replace('__SCENE__', payload), encoding='utf8')
    print(f'Wrote {HTML} ({HTML.stat().st_size/1024:.0f} KiB)')
