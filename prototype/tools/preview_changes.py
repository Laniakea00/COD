"""Overlay detected pieces on the top view for a quick visual check."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from common import WORK, load_survey, pair_name

old_tag, new_tag = sys.argv[1], sys.argv[2]
X0, Y1, RES = -420, 260, 0.5
z = np.load(WORK / f"changes_{pair_name(old_tag, new_tag)}.npz", allow_pickle=True)
im = Image.open(WORK / f"top_{Path(new_tag).name}.png").convert("RGB")
im = Image.blend(im, Image.new("RGB", im.size, (0, 0, 0)), 0.45)
d = ImageDraw.Draw(im)
for tag, key, col in ((new_tag, "added", (40, 255, 120)), (old_tag, "removed", (255, 60, 60))):
    prims = load_survey(tag)
    pre = "new" if key == "added" else "old"
    P, Tr = z[f"{pre}_prim"], z[f"{pre}_tri"]
    for piece in z[key]:
        for k in piece:
            p = prims[P[k]]
            tri = p["pos"][p["idx"][Tr[k]]]
            pts = [((x - X0) / RES, (Y1 - y) / RES) for x, y, _ in tri]
            d.polygon(pts, fill=col)
im.save(WORK / f"changes_{pair_name(old_tag, new_tag)}.png")
print("ok")
