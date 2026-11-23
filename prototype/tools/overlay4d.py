"""Top view of a survey (height + texture) with the 4D model elements of one building drawn on top.

Colour of each outline = scan4d state: green built, red absent, grey hidden, yellow unsure.
Usage: python overlay4d.py <date> <obj> [keys,comma,separated] [res_m] -> work/scan4d/overlay_<date>_<obj>.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import warp as wp
from PIL import Image, ImageDraw

from scan4d import Scan, prepare_elements, to_survey

ROOT = Path(__file__).resolve().parent.parent
COL = {"built": (40, 200, 70), "absent": (230, 40, 40), "hidden": (150, 150, 150), "unsure": (240, 200, 0),
       "outside": (80, 80, 255), "n/a": (80, 80, 80)}


def main():
    date, obj = sys.argv[1], sys.argv[2]
    keys = set(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[3] else None
    res = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1
    wp.init()
    r = json.loads((ROOT / "work" / "scan4d" / f"{date}.json").read_text(encoding="utf-8"))
    T, corr = r["T"], r["corr"]
    els = [e for e in prepare_elements() if e["obj"] == obj and e.get("shape") and (keys is None or e["key"] in keys)]
    scan = Scan(date)
    allp = np.concatenate([to_survey(e["pts"], obj, T, corr.get(obj)) for e in els])
    lo, hi = allp[:, :2].min(0) - 3, allp[:, :2].max(0) + 3
    W, H = int((hi[0] - lo[0]) / res), int((hi[1] - lo[1]) / res)
    xs = lo[0] + (np.arange(W) + 0.5) * res
    ys = hi[1] - (np.arange(H) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    z, col = scan.first_hit_z(np.column_stack([X.ravel(), Y.ravel()]), colours=True)
    z = z.reshape(H, W)
    zr = np.nanpercentile(z, [2, 98])
    t = np.clip((z - zr[0]) / (zr[1] - zr[0]), 0, 1)
    img = col.reshape(H, W, 3).astype(float) * (0.45 + 0.55 * np.nan_to_num(t))[..., None]
    im = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(im)
    for e in els:
        st = r["elements"][e["id"]]["state"]
        p = to_survey(e["pts"], obj, T, corr.get(obj))
        px = (p[:, 0] - lo[0]) / res
        py = (hi[1] - p[:, 1]) / res
        d.rectangle([px.min(), py.min(), px.max(), py.max()], outline=COL[st], width=2)
    out = ROOT / "work" / "scan4d" / f"overlay_{date}_{obj}.png"
    im.save(out)
    print(out, im.size, f"height {zr[0]:.1f}..{zr[1]:.1f} m")


if __name__ == "__main__":
    main()
