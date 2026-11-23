"""Whole cluster: survey top view with footprints of every building of the 4D model (outer outline of its
solid elements) - to see building-level position errors of the model."""
import json, sys
from pathlib import Path
import numpy as np, warp as wp
from PIL import Image, ImageDraw
from scan4d import Scan, prepare_elements, to_survey
ROOT = Path(__file__).resolve().parent.parent
date = sys.argv[1]; res = float(sys.argv[2]) if len(sys.argv) > 2 else 0.4
wp.init()
r = json.loads((ROOT / "work" / "scan4d" / f"{date}.json").read_text(encoding="utf-8"))
T = r["T"]
els = [e for e in prepare_elements() if e.get("shape") and e["key"] in ("ped", "foot", "colA", "colB", "colH", "colL", "col0", "stm", "floor")]
scan = Scan(date)
lo, hi = scan.keep["lo"][:2], scan.keep["hi"][:2]
W, H = int((hi[0] - lo[0]) / res), int((hi[1] - lo[1]) / res)
X, Y = np.meshgrid(lo[0] + (np.arange(W) + .5) * res, hi[1] - (np.arange(H) + .5) * res)
z, col = scan.first_hit_z(np.column_stack([X.ravel(), Y.ravel()]), colours=True)
im = Image.fromarray(col.reshape(H, W, 3)); d = ImageDraw.Draw(im)
for e in els:
    p = to_survey(e["pts"], e["obj"], T)
    px, py = (p[:, 0] - lo[0]) / res, (hi[1] - p[:, 1]) / res
    c = (0, 255, 255) if e["obj"].startswith("1-AF") else ((255, 0, 255) if e["obj"].startswith("1-EC") else (255, 255, 0))
    d.rectangle([px.min(), py.min(), px.max(), py.max()], outline=c, width=1)
for x in np.arange(np.ceil(lo[0] / 50) * 50, hi[0], 50):
    d.line([((x - lo[0]) / res, 0), ((x - lo[0]) / res, H)], fill=(255, 255, 255)); d.text(((x - lo[0]) / res + 2, 2), f"{x:.0f}", fill=(255, 255, 255))
for y in np.arange(np.ceil(lo[1] / 50) * 50, hi[1], 50):
    d.line([(0, (hi[1] - y) / res), (W, (hi[1] - y) / res)], fill=(255, 255, 255)); d.text((2, (hi[1] - y) / res + 2), f"{y:.0f}", fill=(255, 255, 255))
out = ROOT / "work" / "scan4d" / f"overlay_all_{date}.png"; im.save(out); print(out, im.size)
