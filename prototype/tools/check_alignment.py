"""Check whether the 04 and 07 surveys share one coordinate frame.

Compares ground-level height rasters with phase correlation (sub-cell XY shift)
and the median Z difference on flat, stable ground.
"""
import numpy as np
from PIL import Image

from common import WORK, all_vertices, height_raster, load_survey

RES = 0.25

a = all_vertices(load_survey("04"))
b = all_vertices(load_survey("07"))
for n, v in (("04", a), ("07", b)):
    print(n, "verts", len(v), "min", v.min(0).round(2), "max", v.max(0).round(2))

lo = np.minimum(a.min(0), b.min(0))[:2]
hi = np.maximum(a.max(0), b.max(0))[:2]
shape = tuple((np.ceil((hi - lo) / RES).astype(int) + 1)[::-1])
A = height_raster(a, lo, shape, RES)
B = height_raster(b, lo, shape, RES)

both = ~np.isnan(A) & ~np.isnan(B)
D = (B - A)[both]
print("overlap m2", round(both.sum() * RES * RES), "median dZ", round(float(np.median(D)), 3))
print("share |dZ|<5cm", round(float((np.abs(D) < 0.05).mean()), 3), " <15cm", round(float((np.abs(D) < 0.15).mean()), 3))

# Phase correlation on gradient magnitude (edges are stable, absolute heights drift).
def edges(r):
    z = np.nan_to_num(r, nan=np.nanmedian(r))
    gy, gx = np.gradient(z)
    return np.clip(np.hypot(gx, gy), 0, 2)

fa, fb = edges(A), edges(B)
F = np.fft.fft2(fa) * np.conj(np.fft.fft2(fb))
c = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
dy, dx = np.unravel_index(c.argmax(), c.shape)
dy = dy - shape[0] if dy > shape[0] // 2 else dy
dx = dx - shape[1] if dx > shape[1] // 2 else dx
print("phase-corr shift of 07 relative to 04 (m): dx", dx * RES, "dy", dy * RES, "peak", round(float(c.max()), 3))

img = np.clip((np.nan_to_num(A, nan=125) - 128) / 16, 0, 1)
Image.fromarray((img[::-1] * 255).astype(np.uint8)).save(WORK / "dem04.png")
img = np.clip((np.nan_to_num(B, nan=125) - 128) / 16, 0, 1)
Image.fromarray((img[::-1] * 255).astype(np.uint8)).save(WORK / "dem07.png")
