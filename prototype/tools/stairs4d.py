"""Where the stair towers of the energy centres really stand (the model puts them 2.4-7.4 m inside the building;
the photos of 16.11 show masonry towers in the line of the long wall).

Around the model's stair of each energy centre the survey's surface height above the building's ±0.000 is sampled
on a 0.25 m grid (model plan coordinates u, v). Cells 4-10 m high are tall structure; columns are thin, so cells
within 0.35 m of a column are left out. The largest compact cluster of tall cells near the model position is the
tower: its box (u0, v0, u1, v1) and median height are written per building.

Usage: python stairs4d.py [date]     default: the last survey -> work/scan4d/stairs.json
"""
import json
import sys

import numpy as np
import warp as wp
from scipy import ndimage

from model4d import elements
from scan4d import OUT, Scan, to_survey

RES = 0.25
SEARCH = 12.0          # m around the model position
H_MIN, H_MAX = 4.0, 10.0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    wp.config.quiet = True
    wp.init()
    hist = json.loads((OUT / "history.json").read_text(encoding="utf-8"))
    date = sys.argv[1] if len(sys.argv) > 1 else hist["dates"][-1]
    run = json.loads((OUT / f"{date}.json").read_text(encoding="utf-8"))
    scan = Scan(date)
    els, _ = elements()
    res = {}
    for st in [e for e in els if e["key"] == "stair"]:
        obj = st["obj"]
        cols = np.array([[(c["lo"][0] + c["hi"][0]) / 2, (c["lo"][1] + c["hi"][1]) / 2]
                         for c in els if c["obj"] == obj and c["key"].startswith("col")])
        cu, cv = (st["lo"][:2] + st["hi"][:2]) / 2
        us = np.arange(cu - SEARCH, cu + SEARCH, RES)
        vs = np.arange(cv - SEARCH, cv + SEARCH, RES)
        U, V = np.meshgrid(us, vs)
        P = to_survey(np.column_stack([U.ravel(), V.ravel(), np.zeros(U.size)]), obj, run["T"], run["corr"].get(obj))
        zh, col = scan.first_hit_z(P[:, :2], colours=True)
        h = (zh - P[:, 2]).reshape(U.shape)
        c = col.reshape(U.shape + (3,)).astype(float)
        mx, mn = c.max(-1), c.min(-1)
        white = (mx >= 140) & ((mx - mn) / np.maximum(mx, 1) <= 0.18)   # masonry: light, grey-white (not blue deck, red steel)
        tall = (h >= H_MIN) & (h <= H_MAX) & white
        if len(cols):
            dcol = np.min(np.hypot(U.ravel()[:, None] - cols[None, :, 0], V.ravel()[:, None] - cols[None, :, 1]), 1).reshape(U.shape)
            tall &= dcol > 0.35
        lab, n = ndimage.label(tall)
        best = None
        for k in range(1, n + 1):
            m = lab == k
            area = m.sum() * RES * RES
            if area < 4.0:
                continue
            uu, vv = U[m], V[m]
            box = (uu.min(), vv.min(), uu.max() + RES, vv.max() + RES)
            fill = area / ((box[2] - box[0]) * (box[3] - box[1]))
            dist = np.hypot((box[0] + box[2]) / 2 - cu, (box[1] + box[3]) / 2 - cv)
            if fill < 0.4 or max(box[2] - box[0], box[3] - box[1]) > 9 or min(box[2] - box[0], box[3] - box[1]) < 1.6:
                continue                               # not a compact block (a slab edge, a crane, ...)
            score = area - dist
            if best is None or score > best[0]:
                best = (score, box, float(np.median(h[m])), area, fill, dist)
        if best:
            _, box, hm, area, fill, dist = best
            res[obj] = dict(u0=round(box[0], 2), v0=round(box[1], 2), u1=round(box[2], 2), v1=round(box[3], 2),
                            height=round(hm, 2), area=round(area, 1), fill=round(fill, 2),
                            model=[round(float(x), 2) for x in (*st["lo"][:2], *st["hi"][:2])])
            print(f"{obj}: tower {box[2]-box[0]:.1f} x {box[3]-box[1]:.1f} m, h {hm:.1f} m at u {box[0]:.1f}..{box[2]:.1f}, "
                  f"v {box[1]:.1f}..{box[3]:.1f} (model u {st['lo'][0]:.1f}..{st['hi'][0]:.1f}, v {st['lo'][1]:.1f}..{st['hi'][1]:.1f}); "
                  f"fill {fill:.2f}, {dist:.1f} m from the model")
        else:
            print(f"{obj}: no tower found")
    (OUT / "stairs.json").write_text(json.dumps(dict(date=date, towers=res), indent=1), encoding="utf-8")
    print("written", OUT / "stairs.json")


if __name__ == "__main__":
    main()
