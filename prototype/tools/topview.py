"""Render a coarse top-down colour view of a survey (vertex colours sampled from textures).
Usage: python topview.py <tag> xmin ymin xmax ymax res out.png
"""
import sys

import numpy as np
from PIL import Image

from common import load_survey

Image.MAX_IMAGE_PIXELS = None

tag = sys.argv[1]
xmin, ymin, xmax, ymax, res = map(float, sys.argv[2:7])
out = sys.argv[7]

W, H = int((xmax - xmin) / res), int((ymax - ymin) / res)
img = np.zeros((H, W, 3), np.uint8)
zbuf = np.full((H, W), -1e9)
for p in load_survey(tag):
    v = p["pos"]
    m = (v[:, 0] >= xmin) & (v[:, 0] < xmax) & (v[:, 1] >= ymin) & (v[:, 1] < ymax)
    if not m.any():
        continue
    tex = np.asarray(Image.open(p["tex"]).convert("RGB"))
    th, tw = tex.shape[:2]
    # Sample along each triangle too (centroid + vertices) for denser coverage.
    tri = p["idx"]
    keep = m[tri].any(1)
    tri = tri[keep]
    pts, uvs = [], []
    for w in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1 / 3, 1 / 3, 1 / 3), (0.5, 0.5, 0), (0, 0.5, 0.5), (0.5, 0, 0.5)):
        pts.append(v[tri[:, 0]] * w[0] + v[tri[:, 1]] * w[1] + v[tri[:, 2]] * w[2])
        uvs.append(p["uv"][tri[:, 0]] * w[0] + p["uv"][tri[:, 1]] * w[1] + p["uv"][tri[:, 2]] * w[2])
    pts, uvs = np.concatenate(pts), np.concatenate(uvs)
    col = tex[np.clip((uvs[:, 1] * th).astype(int), 0, th - 1), np.clip((uvs[:, 0] * tw).astype(int), 0, tw - 1)]
    i = ((ymax - pts[:, 1]) / res).astype(int)
    j = ((pts[:, 0] - xmin) / res).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < H) & (j < W)
    i, j, z, col = i[ok], j[ok], pts[ok, 2], col[ok]
    o = np.argsort(z)
    img[i[o], j[o]] = col[o]
Image.fromarray(img).save(out)
print(out, W, H)
