"""Render a BEFORE | AFTER top-down snapshot for every change of a survey pair.

Each change is cropped around its bbox from the textured meshes of both surveys,
the changed area is outlined in magenta, and a scale bar is added. The images are
what Cosmos Reason looks at (label.py) and what the viewer shows next to a change.

Usage: python snapshots.py <old_date> <new_date> [id ...]
       e.g. python snapshots.py 2026-11-04 2026-11-07
Writes work/snapshots/<old>_<new>/<id>.jpg
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "work" / "site"
OUT = ROOT / "work" / "snapshots"
PX = 512            # panel size, pixels
PAD = 0.35          # share of the bbox added around it
MIN_SIDE = 14.0     # m, smallest crop
MAX_SAMPLES = 96    # cap of subdivisions per triangle edge
OUTLINE = (255, 0, 255)

Image.MAX_IMAGE_PIXELS = None


def font(size):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


class Survey:
    def __init__(self, date):
        d = SITE / date
        self.date = date
        self.prims = {}
        for m in json.loads((d / "meta.json").read_text()):
            pos = np.fromfile(d / f"{m['name']}.pos", np.float32).reshape(-1, 3).astype(np.float64)
            uv = np.fromfile(d / f"{m['name']}.uv", np.float32).reshape(-1, 2)
            idx = np.fromfile(d / f"{m['name']}.idx", np.uint32).reshape(-1, 3)
            tex = np.asarray(Image.open(d / m["tex"]).convert("RGB"))
            tri = pos[idx]
            self.prims[m["node"]] = dict(pos=pos, uv=uv, idx=idx, tex=tex,
                                         lo=tri[:, :, :2].min(1), hi=tri[:, :, :2].max(1))

    def samples(self, node, tris, x0, y1, res):
        """Dense surface samples (pixel row, col, z, colour) of the given triangles."""
        p = self.prims[node]
        V, UV = p["pos"][p["idx"][tris]], p["uv"][p["idx"][tris]]
        pc = np.stack([(V[..., 0] - x0) / res, (y1 - V[..., 1]) / res], -1)
        edge = np.max(np.linalg.norm(pc - np.roll(pc, 1, 1), axis=-1), 1)
        n = np.clip(np.ceil(edge * 1.5).astype(int) + 1, 1, MAX_SAMPLES)
        out = []
        for k in np.unique(n):
            sel = n == k
            a, b = np.meshgrid(np.arange(k + 1), np.arange(k + 1))
            keep = a + b <= k
            w = np.stack([a[keep], b[keep], k - a[keep] - b[keep]], 1) / k
            P = np.einsum("sk,tkd->tsd", w, V[sel]).reshape(-1, 3)
            T = np.einsum("sk,tkd->tsd", w, UV[sel]).reshape(-1, 2)
            out.append((P, T))
        P = np.concatenate([o[0] for o in out])
        T = np.concatenate([o[1] for o in out])
        th, tw = p["tex"].shape[:2]
        col = p["tex"][np.clip((T[:, 1] * th).astype(int), 0, th - 1), np.clip((T[:, 0] * tw).astype(int), 0, tw - 1)]
        return ((y1 - P[:, 1]) / res).astype(int), ((P[:, 0] - x0) / res).astype(int), P[:, 2], col

    def render(self, x0, y1, side, highlight):
        """Top view (max-Z) of the square [x0, x0+side] x [y1-side, y1]; mask of highlighted triangles."""
        res = side / PX
        img = np.zeros((PX, PX, 3), np.uint8)
        zb = np.full((PX, PX), -np.inf)
        mask = np.zeros((PX, PX), bool)
        for node, p in self.prims.items():
            hit = (p["hi"][:, 0] >= x0) & (p["lo"][:, 0] <= x0 + side) & (p["hi"][:, 1] >= y1 - side) & (p["lo"][:, 1] <= y1)
            tris = np.nonzero(hit)[0]
            if len(tris):
                i, j, z, col = self.samples(node, tris, x0, y1, res)
                ok = (i >= 0) & (j >= 0) & (i < PX) & (j < PX)
                i, j, z, col = i[ok], j[ok], z[ok], col[ok]
                o = np.argsort(z)
                img[i[o], j[o]] = col[o]
                zb[i[o], j[o]] = z[o]
            if highlight.get(node):
                i, j, _, _ = self.samples(node, np.asarray(highlight[node]), x0, y1, res)
                ok = (i >= 0) & (j >= 0) & (i < PX) & (j < PX)
                mask[i[ok], j[ok]] = True
        # Fill pinholes between samples with the average of valid neighbours.
        valid = np.isfinite(zb)
        for _ in range(2):
            k = np.ones((3, 3))
            cnt = ndimage.convolve(valid.astype(float), k, mode="constant")
            acc = np.stack([ndimage.convolve(img[..., c] * valid, k, mode="constant") for c in range(3)], -1)
            fill = ~valid & (cnt > 0)
            img[fill] = (acc[fill] / cnt[fill, None]).astype(np.uint8)
            valid |= fill
        return img, mask


def outline(mask):
    m = ndimage.binary_closing(mask, iterations=3)
    m = ndimage.binary_fill_holes(m)
    return ndimage.binary_dilation(m, iterations=4) & ~ndimage.binary_dilation(m, iterations=2)


def panel(img, ring, title, side):
    im = img.copy()
    im[ring] = OUTLINE
    pil = Image.fromarray(im)
    d = ImageDraw.Draw(pil)
    # Scale bar: a round length close to a quarter of the crop.
    bar = min((1, 2, 5, 10, 20, 50), key=lambda m: abs(m - side / 4))
    L = bar / side * PX
    d.rectangle([12, PX - 22, 12 + L, PX - 16], fill=(255, 255, 255), outline=(0, 0, 0))
    d.text((12, PX - 44), f"{bar} m", fill=(255, 255, 255), font=font(16), stroke_width=2, stroke_fill=(0, 0, 0))
    d.text((10, 8), title, fill=(255, 255, 255), font=font(20), stroke_width=3, stroke_fill=(0, 0, 0))
    return pil


def crop_square(change):
    (x0, y0, _), (x1, y1, _) = change["bbox"]
    side = max(x1 - x0, y1 - y0) * (1 + 2 * PAD)
    side = max(side, MIN_SIDE)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return cx - side / 2, cy + side / 2, side


def snapshot(old, new, change):
    x0, y1, side = crop_square(change)
    hl = {"old": {}, "new": {}}
    for part in change["parts"]:
        hl[part["side"]].setdefault(part["node"], []).extend(part["tris"])
    a, ma = old.render(x0, y1, side, hl["old"])
    b, mb = new.render(x0, y1, side, hl["new"])
    ring = outline(ma | mb)
    gap = 8
    sheet = Image.new("RGB", (2 * PX + gap, PX), (20, 20, 22))
    sheet.paste(panel(a, ring, f"BEFORE  {old.date}", side), (0, 0))
    sheet.paste(panel(b, ring, f"AFTER  {new.date}", side), (PX + gap, 0))
    return sheet


def main():
    o, n = sys.argv[1], sys.argv[2]
    only = set(sys.argv[3:])
    data = json.loads((ROOT / "viewer" / "data" / f"changes_{o}_{n}.json").read_text(encoding="utf-8"))
    old, new = Survey(o), Survey(n)
    dst = OUT / f"{o}_{n}"
    dst.mkdir(parents=True, exist_ok=True)
    for c in data["changes"]:
        if only and str(c["id"]) not in only:
            continue
        snapshot(old, new, c).save(dst / f"{c['id']}.jpg", quality=88)
        print(c["id"], c["kind"], end="  ", flush=True)
    print("\n", dst)


if __name__ == "__main__":
    main()
