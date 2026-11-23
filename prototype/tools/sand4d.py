"""Sand backfill inside the computing halls (1-AF01, 1-AF02), measured on every survey.

The 4D model has no backfill element in the halls: between the blinding (top -2.28 m) and the underside of the
floor slab (-0.20 m) the model is empty. On site it is filled with sand after the footings (user, 16.11).
Here the hall floor is cut into CELL x CELL m cells; in each cell the scan's first surface from above is taken on
a grid of points away from the footings and pedestals (whose tops at -0.5 m would look like fill). A cell is
filled when most of its points have surface at most FILL_DROP below the underside of the slab, i.e. the pit is
no longer open there. Construction only adds: a cell filled once stays filled.

Usage: python sand4d.py      -> work/scan4d/sand.json
"""
import json
import sys

import numpy as np
import warp as wp

from model4d import elements
from scan4d import OUT, Scan, to_survey

CELL = 4.0          # m
FILL_DROP = 0.6     # m below the underside of the floor slab still counts as filled (surface not levelled yet)
MIN_PTS = 6
HALLS = ("1-AF01", "1-AF02")


def cells_of(obj, els):
    floor = next(e for e in els if e["obj"] == obj and e["key"] == "floor")
    blind = [e for e in els if e["obj"] == obj and e["key"] == "blind"]
    solid = [e for e in els if e["obj"] == obj and e["key"] in ("foot", "ped", "fml", "fm7", "fp1", "stm", "chan")]
    u0, v0 = floor["lo"][:2]
    u1, v1 = floor["hi"][:2]
    z_top = float(floor["lo"][2])
    z_bot = float(max(b["hi"][2] for b in blind)) if blind else z_top - 2.0
    cells = []
    for a in np.arange(u0, u1 - 1e-6, CELL):
        for b in np.arange(v0, v1 - 1e-6, CELL):
            cells.append((float(a), float(b), float(min(a + CELL, u1)), float(min(b + CELL, v1))))
    boxes = np.array([[s["lo"][0] - 0.3, s["lo"][1] - 0.3, s["hi"][0] + 0.3, s["hi"][1] + 0.3] for s in solid])
    pts = []
    for a, b, c, d in cells:
        g = np.stack(np.meshgrid(np.linspace(a + 0.3, c - 0.3, 6), np.linspace(b + 0.3, d - 0.3, 6)), -1).reshape(-1, 2)
        inside = ((g[:, None, 0] >= boxes[None, :, 0]) & (g[:, None, 0] <= boxes[None, :, 2]) &
                  (g[:, None, 1] >= boxes[None, :, 1]) & (g[:, None, 1] <= boxes[None, :, 3])).any(1) if len(boxes) else np.zeros(len(g), bool)
        pts.append(g[~inside])
    return cells, pts, z_top, z_bot


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    wp.config.quiet = True
    wp.init()
    els, _ = elements()
    hist = json.loads((OUT / "history.json").read_text(encoding="utf-8"))
    dates = hist["dates"]
    halls = {obj: cells_of(obj, els) for obj in HALLS}
    out = dict(cell=CELL, halls={}, dates=dates, filled={})
    for obj, (cells, _, z_top, z_bot) in halls.items():
        out["halls"][obj] = dict(cells=[[round(c[0], 2), round(c[1], 2), round(c[2], 2), round(c[3], 2)] for c in cells],
                                 z_top=round(z_top, 3), z_bot=round(z_bot, 3))
    prev = {obj: np.zeros(len(halls[obj][0]), bool) for obj in HALLS}
    for d in dates:
        run = json.loads((OUT / f"{d}.json").read_text(encoding="utf-8"))
        scan = Scan(d)
        out["filled"][d] = {}
        for obj, (cells, pts, z_top, _) in halls.items():
            filled = np.zeros(len(cells), bool)
            for k, g in enumerate(pts):
                if len(g) < MIN_PTS:
                    continue
                P = to_survey(np.column_stack([g, np.full(len(g), z_top)]), obj, run["T"], run["corr"].get(obj))
                rel = scan.first_hit_z(P[:, :2]) - P[:, 2]
                ok = ~np.isnan(rel)
                if ok.sum() >= MIN_PTS:
                    filled[k] = np.mean(rel[ok] >= -FILL_DROP) >= 0.6
            filled |= prev[obj]
            prev[obj] = filled
            out["filled"][d][obj] = filled.astype(int).tolist()
            print(f"{d} {obj}: filled {filled.sum()} of {len(cells)} cells ({filled.mean():.0%})", flush=True)
    (OUT / "sand.json").write_text(json.dumps(out), encoding="utf-8")
    print("written", OUT / "sand.json")


if __name__ == "__main__":
    main()
