"""Register a top-down screenshot (e.g. platform orthophoto with zones drawn on it)
to survey coordinates, by brute-force search over rotation/scale + phase correlation
against our own top view (work/top07.png: x -420..-20, y 260..-40, 0.5 m/px).

Usage: python register_image.py <image> x0 x1 y0 y1 [x0 x1 y0 y1 ...]
Prints each image-space rectangle as a polygon in survey coordinates.
"""
import sys

import numpy as np
from PIL import Image, ImageFilter

from common import WORK

X0, Y1, RES = -420.0, 260.0, 0.5


def prep(im):
    g = im.convert("L").filter(ImageFilter.GaussianBlur(1.5))
    a = np.asarray(g, np.float64)
    gy, gx = np.gradient(a)
    return np.hypot(gx, gy)


ref_img = Image.open(WORK / "top07.png")
ref = prep(ref_img)
H, W = ref.shape
src = Image.open(sys.argv[1]).convert("RGB")
# Paint red annotation lines with neighbouring colour so they don't drive the match.
arr = np.asarray(src).copy()
red = (arr[:, :, 0] > 170) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80)
arr[red] = 128
src = Image.fromarray(arr)

best = None
FR = np.fft.fft2(ref)
for scale in np.arange(0.80, 1.30, 0.02):
    for ang in np.arange(-10, 10.01, 0.5):
        im = src.resize((int(src.width * scale), int(src.height * scale)), Image.BILINEAR).rotate(ang, expand=True, fillcolor=(128, 128, 128))
        if im.width > W or im.height > H:
            continue
        p = prep(im)
        canvas = np.zeros_like(ref)
        canvas[: p.shape[0], : p.shape[1]] = p
        F = FR * np.conj(np.fft.fft2(canvas))
        c = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
        k = c.argmax()
        if best is None or c.flat[k] > best[0]:
            dy, dx = np.unravel_index(k, c.shape)
            best = (c.flat[k], scale, ang, dx, dy, im.size)
peak, scale, ang, dx, dy, (rw, rh) = best
print(f"best peak={peak:.3f} scale={scale:.2f} rot={ang}° offset=({dx},{dy})")


def img_to_survey(u, v):
    # 1) scale  2) rotate about image centre with PIL's expand semantics  3) offset  4) pixels -> metres
    sw, sh = src.width * scale, src.height * scale
    x, y = u * scale - sw / 2, v * scale - sh / 2
    t = np.deg2rad(ang)  # PIL rotates counter-clockwise on screen (y down)
    xr = x * np.cos(t) + y * np.sin(t)
    yr = -x * np.sin(t) + y * np.cos(t)
    px, py = xr + rw / 2 + dx, yr + rh / 2 + dy
    return round(X0 + px * RES, 1), round(Y1 - py * RES, 1)


vals = list(map(float, sys.argv[2:]))
for i in range(0, len(vals), 4):
    x0, x1, y0, y1 = vals[i : i + 4]
    print([list(img_to_survey(u, v)) for u, v in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
