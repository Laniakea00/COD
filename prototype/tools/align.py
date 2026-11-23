"""Estimate the XYZ shift that brings survey <tag> into the frame of survey <ref>.

1) coarse XY: phase correlation of height-edge rasters (0.5 m) over the whole overlap;
2) fine XYZ: point-to-nearest-point ICP (translation only) on the site area, trimmed.
Usage: python align.py <ref> <tag>
"""
import sys

import numpy as np
from scipy.spatial import cKDTree

from common import all_vertices, height_raster, load_survey

SITE = (-385, -45, -20, 230)   # x0, x1, y0, y1 — construction site around the zones
ref, tag = sys.argv[1], sys.argv[2]
a, b = all_vertices(load_survey(ref)), all_vertices(load_survey(tag))


def crop(v, pad=0):
    x0, x1, y0, y1 = SITE
    return v[(v[:, 0] > x0 - pad) & (v[:, 0] < x1 + pad) & (v[:, 1] > y0 - pad) & (v[:, 1] < y1 + pad)]


RES = 0.5
lo = np.minimum(a.min(0), b.min(0))[:2]
hi = np.maximum(a.max(0), b.max(0))[:2]
shape = tuple((np.ceil((hi - lo) / RES).astype(int) + 1)[::-1])


def edges(v):
    r = height_raster(v, lo, shape, RES)
    z = np.nan_to_num(r, nan=np.nanmedian(r))
    gy, gx = np.gradient(z)
    return np.clip(np.hypot(gx, gy), 0, 2)


F = np.fft.fft2(edges(a)) * np.conj(np.fft.fft2(edges(b)))
c = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
dy, dx = np.unravel_index(c.argmax(), c.shape)
dy = dy - shape[0] if dy > shape[0] // 2 else dy
dx = dx - shape[1] if dx > shape[1] // 2 else dx
t = np.array([dx * RES, dy * RES, 0.0])
print(f"coarse shift {t[:2]} peak {c.max():.3f}")

A = crop(a, 30)
tree = cKDTree(A)
B0 = crop(b + t, 0)
B0 = B0[np.random.default_rng(0).choice(len(B0), min(len(B0), 300000), replace=False)]
for it in range(30):
    d, j = tree.query(B0 + t, k=1, workers=-1)
    keep = d < np.percentile(d, 70)
    step = np.median(A[j[keep]] - (B0[keep] + t), axis=0)
    t += step
    if np.linalg.norm(step) < 1e-3:
        break
d, _ = tree.query(B0 + t, k=1, workers=-1)
print(f"refined shift {np.round(t, 3)} after {it + 1} it; median residual {np.median(d):.3f} m, share<5cm {np.mean(d < 0.05):.2f}")
print("SHIFT", *np.round(t, 3))
