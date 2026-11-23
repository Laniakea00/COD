"""Per-piece features (shape, height, colour) + a contact sheet of top/side views,
used to tell construction changes from vehicles and other equipment.

Usage: python features.py 04 07   -> work/features_04_07.json, work/sheet_04_07.png
"""
import colorsys
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

from common import WORK, load_survey, pair_name

Image.MAX_IMAGE_PIXELS = None


def piece_triangles(prims, P, Tr, sel):
    """Corners (n,3,3) and centroid colours (n,3) of a piece."""
    corners, cols = [], []
    for pi in np.unique(P[sel]):
        p = prims[pi]
        t = p["idx"][Tr[sel[P[sel] == pi]]]
        corners.append(p["pos"][t])
        uv = p["uv"][t].mean(1)
        tex = p.setdefault("_tex", np.asarray(Image.open(p["tex"]).convert("RGB")))
        th, tw = tex.shape[:2]
        cols.append(tex[np.clip((uv[:, 1] * th).astype(int), 0, th - 1), np.clip((uv[:, 0] * tw).astype(int), 0, tw - 1)])
    return np.concatenate(corners), np.concatenate(cols)


def features(corners, cols, h):
    cen = corners.mean(1)
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    n = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(n, axis=1)
    nz = np.abs(n[:, 2]) / np.maximum(np.linalg.norm(n, axis=1), 1e-9)
    xy = cen[:, :2] - cen[:, :2].mean(0)
    ev, evec = np.linalg.eigh(np.cov(xy.T) + 1e-9 * np.eye(2))
    proj = xy @ evec
    length, width = np.ptp(proj[:, 1]), np.ptp(proj[:, 0])
    hsv = np.array([colorsys.rgb_to_hsv(*(c / 255.0)) for c in cols])
    w = area / area.sum()
    yellow = ((hsv[:, 0] > 0.10) & (hsv[:, 0] < 0.18) & (hsv[:, 1] > 0.45) & (hsv[:, 2] > 0.45))
    green = ((hsv[:, 0] > 0.22) & (hsv[:, 0] < 0.45) & (hsv[:, 1] > 0.35) & (hsv[:, 2] > 0.30))
    white = (hsv[:, 1] < 0.12) & (hsv[:, 2] > 0.80)
    red = ((hsv[:, 0] < 0.04) | (hsv[:, 0] > 0.95)) & (hsv[:, 1] > 0.45)
    return dict(
        area=round(float(area.sum()), 1), length=round(float(length), 1), width=round(float(width), 1),
        h10=round(float(np.percentile(h, 10)), 2), h50=round(float(np.percentile(h, 50)), 2), h90=round(float(np.percentile(h, 90)), 2),
        flat=round(float((w * nz).sum()), 2),
        yellow=round(float((w * yellow).sum()), 2), green=round(float((w * green).sum()), 2),
        white=round(float((w * white).sum()), 2), red=round(float((w * red).sum()), 2),
        sat=round(float((w * hsv[:, 1]).sum()), 2),
    )


def thumb(corners, cols, size=150):
    """Top view (left) and side view along the long axis (right)."""
    img = Image.new("RGB", (size * 2, size), (20, 22, 26))
    d = ImageDraw.Draw(img)
    cen = corners.reshape(-1, 3).mean(0)
    span = max(np.ptp(corners[..., 0]), np.ptp(corners[..., 1]), np.ptp(corners[..., 2]), 4) * 1.1
    s = size / span
    order = np.argsort(corners[:, :, 2].mean(1))
    for k in order:
        pts = [(size / 2 + (x - cen[0]) * s, size / 2 - (y - cen[1]) * s) for x, y, _ in corners[k]]
        d.polygon(pts, fill=tuple(int(v) for v in cols[k]))
    order = np.argsort(corners[:, :, 1].mean(1))
    for k in order:
        pts = [(size + size / 2 + (x - cen[0]) * s, size / 2 - (z - cen[2]) * s) for x, _, z in corners[k]]
        d.polygon(pts, fill=tuple(int(v) for v in cols[k]))
    return img


if __name__ == "__main__":
    old_tag, new_tag = sys.argv[1], sys.argv[2]
    z = np.load(WORK / f"changes_{pair_name(old_tag, new_tag)}.npz", allow_pickle=True)
    prims = {"new": load_survey(new_tag), "old": load_survey(old_tag)}
    rows, thumbs = [], []
    for key, side in (("added", "new"), ("removed", "old")):
        for i, sel in enumerate(z[key]):
            sel = np.asarray(sel, np.int64)
            corners, cols = piece_triangles(prims[side], z[f"{side}_prim"], z[f"{side}_tri"], sel)
            f = features(corners, cols, z[f"{side}_h"][sel])
            f.update(kind=key, i=i, xy=np.round(corners.reshape(-1, 3)[:, :2].mean(0)).tolist())
            rows.append(f)
            thumbs.append(thumb(corners, cols))
    (WORK / f"features_{pair_name(old_tag, new_tag)}.json").write_text(json.dumps(rows, indent=0))
    cols_n = 6
    sheet = Image.new("RGB", (cols_n * 300, ((len(thumbs) + cols_n - 1) // cols_n) * 168), (0, 0, 0))
    d = ImageDraw.Draw(sheet)
    for k, (t, r) in enumerate(zip(thumbs, rows)):
        x, y = (k % cols_n) * 300, (k // cols_n) * 168
        sheet.paste(t, (x, y))
        d.text((x + 4, y + 151), f"{k} {r['kind'][0]}{r['i']} a{r['area']:.0f} h{r['h10']:.1f}/{r['h90']:.1f} L{r['length']:.0f} y{r['yellow']} g{r['green']}", fill=(255, 255, 255))
    sheet.save(WORK / f"sheet_{pair_name(old_tag, new_tag)}.png")
    for k, r in enumerate(rows):
        print(k, r)
