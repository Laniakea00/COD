"""Cut the construction site out of a full survey and repack its textures.

The full models cover ~1.8 km² and weigh 30-100 MB; the site is a few % of that.
We keep triangles inside SITE, find which parts of each texture atlas they use
(cells on a 128x128 grid, grown by one cell), copy only those parts into new
4096² pages (optionally downscaled) and remap UVs. Triangle order inside every
output page is deterministic, so change detection can refer to (page, triangle).

Usage: python prepare.py <srcTag> <outTag> [scale] [rotDeg dx dy dz]
  srcTag  folder in work/ produced by dump.mjs / obj_dump.py
  outTag  folder name under work/site/
  scale   texture scale (default 0.5)
  rotDeg dx dy dz  optional rotation about Z + shift into the common frame
"""
import json
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

from common import WORK, load_survey

Image.MAX_IMAGE_PIXELS = None
SITE = (-385, -45, -20, 230)
GRID = 128
PAGE = 4096
GAP = 4

src, out_tag = sys.argv[1], sys.argv[2]
scale = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
rot_deg = float(sys.argv[4]) if len(sys.argv) >= 8 else 0.0
shift = np.array([float(a) for a in sys.argv[5:8]]) if len(sys.argv) >= 8 else np.zeros(3)
_t = np.deg2rad(rot_deg)
ROT = np.array([[np.cos(_t), -np.sin(_t), 0], [np.sin(_t), np.cos(_t), 0], [0, 0, 1]])


def to_frame(v):
    return v @ ROT.T + shift
out = WORK / "site" / out_tag
out.mkdir(parents=True, exist_ok=True)
for old_file in out.iterdir():  # regenerated output, drop stale pages from earlier runs
    old_file.unlink()

blocks = []   # dict(prim, label, rect=(x0,y0,x1,y1) px in source, w, h scaled)
prims = load_survey(src)
kept = []
for pi, p in enumerate(prims):
    v = to_frame(p["pos"])
    c = v[p["idx"]].mean(1)
    x0, x1, y0, y1 = SITE
    sel = np.nonzero((c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > y0) & (c[:, 1] < y1))[0]
    if len(sel) == 0:
        continue
    tex = Image.open(p["tex"])
    W, H = tex.size
    cw, ch = W / GRID, H / GRID
    tri = p["idx"][sel]
    uvp = p["uv"][tri] * [W, H]                       # (n,3,2) pixels
    cmin = np.clip(np.floor(uvp.min(1) / [cw, ch]).astype(int), 0, GRID - 1)
    cmax = np.clip(np.floor(uvp.max(1) / [cw, ch]).astype(int), 0, GRID - 1)
    grid = np.zeros((GRID, GRID), bool)
    span = (cmax - cmin).max(1)
    small = span <= 3
    for ox in range(4):
        for oy in range(4):
            m = small & (cmin[:, 0] + ox <= cmax[:, 0]) & (cmin[:, 1] + oy <= cmax[:, 1])
            grid[cmin[m, 1] + oy, cmin[m, 0] + ox] = True
    for k in np.nonzero(~small)[0]:
        grid[cmin[k, 1]:cmax[k, 1] + 1, cmin[k, 0]:cmax[k, 0] + 1] = True
    grid = ndimage.binary_dilation(grid, structure=np.ones((3, 3)))
    lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
    # Component of each triangle = component of its first corner's cell (all corners share it).
    vc = np.clip(np.floor(uvp[:, 0] / [cw, ch]).astype(int), 0, GRID - 1)
    tlab = lab[vc[:, 1], vc[:, 0]]
    for L, sl in enumerate(ndimage.find_objects(lab), 1):
        r = (int(sl[1].start * cw), int(sl[0].start * ch), int(np.ceil(sl[1].stop * cw)), int(np.ceil(sl[0].stop * ch)))
        bw, bh = max(1, round((r[2] - r[0]) * scale)), max(1, round((r[3] - r[1]) * scale))
        blocks.append(dict(prim=pi, label=L, rect=r, w=bw, h=bh))
    kept.append(dict(prim=pi, sel=sel, tlab=tlab))
    print(f"{p['name']}: {len(sel)} tris, {n} texture blocks, {grid.mean():.0%} of atlas")

# Shelf packing into PAGE x PAGE pages.
# First-fit over all open shelves of all pages (much denser than a single running shelf).
order = sorted(range(len(blocks)), key=lambda i: (-blocks[i]["h"], -blocks[i]["w"]))
shelves = []          # [page, y, height, x_used]
page_top = [GAP]      # next free y per page
for i in order:
    b = blocks[i]
    if b["w"] + 2 * GAP > PAGE or b["h"] + 2 * GAP > PAGE:
        raise SystemExit(f"block too large: {b}")
    for s in shelves:
        if b["h"] <= s[2] and s[3] + b["w"] + GAP <= PAGE:
            b.update(page=s[0], px=s[3], py=s[1])
            s[3] += b["w"] + GAP
            break
    else:
        pg = next((k for k, top in enumerate(page_top) if top + b["h"] + GAP <= PAGE), None)
        if pg is None:
            page_top.append(GAP)
            pg = len(page_top) - 1
        shelves.append([pg, page_top[pg], b["h"], GAP + b["w"] + GAP])
        b.update(page=pg, px=GAP, py=page_top[pg])
        page_top[pg] += b["h"] + GAP
n_pages = len(page_top)
bmap = {(b["prim"], b["label"]): b for b in blocks}

# Page images
canvases = [Image.new("RGB", (PAGE, PAGE), (90, 85, 80)) for _ in range(n_pages)]
for pi in sorted({b["prim"] for b in blocks}):
    tex = Image.open(prims[pi]["tex"]).convert("RGB")
    for b in (b for b in blocks if b["prim"] == pi):
        crop = tex.crop(b["rect"]).resize((b["w"], b["h"]), Image.LANCZOS)
        canvases[b["page"]].paste(crop, (b["px"], b["py"]))
# Trim the last page to its used height (power of two not required for WebGL2).
last_h = max(b["py"] + b["h"] for b in blocks if b["page"] == n_pages - 1) + GAP
canvases[-1] = canvases[-1].crop((0, 0, PAGE, min(PAGE, int(np.ceil(last_h / 64) * 64))))

# Geometry per output page
geo = [dict(pos=[], uv=[], idx=[], n=0) for _ in range(n_pages)]
for k in kept:
    p = prims[k["prim"]]
    W, H = Image.open(p["tex"]).size
    tri = p["idx"][k["sel"]]
    for L in np.unique(k["tlab"]):
        b = bmap[(k["prim"], int(L))]
        t = tri[k["tlab"] == L]
        uniq, inv = np.unique(t.ravel(), return_inverse=True)
        uvp = p["uv"][uniq] * [W, H]
        nuv = (np.array([b["px"], b["py"]]) + (uvp - b["rect"][:2]) * scale)
        g = geo[b["page"]]
        ph = canvases[b["page"]].height
        g["pos"].append(to_frame(p["pos"][uniq]).astype(np.float32))
        g["uv"].append((nuv / [PAGE, ph]).astype(np.float32))
        g["idx"].append((inv.reshape(-1, 3) + g["n"]).astype(np.uint32))
        g["n"] += len(uniq)

meta = []
for i, g in enumerate(geo):
    name = f"p{i:02d}"
    pos, uv, idx = np.concatenate(g["pos"]), np.concatenate(g["uv"]), np.concatenate(g["idx"])
    pos.tofile(out / f"{name}.pos")
    uv.tofile(out / f"{name}.uv")
    idx.tofile(out / f"{name}.idx")
    canvases[i].save(out / f"{name}.jpg", quality=78, optimize=True)
    meta.append(dict(name=name, verts=len(pos), tris=len(idx), tex=f"{name}.jpg", node=name, world=None))
(out / "meta.json").write_text(json.dumps(meta, indent=1))
sz = sum(f.stat().st_size for f in out.iterdir())
print(f"{out_tag}: {sum(m['tris'] for m in meta)} tris on {n_pages} page(s), {sz / 1e6:.1f} MB raw")
