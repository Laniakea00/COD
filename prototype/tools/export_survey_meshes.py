"""Survey meshes for the 4D page's fact mode: one file per survey date, in the page's own coordinates.

For each survey (work/site/<date>, the Agisoft mesh as the platform shows it):
  * cropped to the zones of interest of stage I plus a margin;
  * moved into the 4D page frame with that survey's registration (work/scan4d/<date>.json, T = rotation, shift
    and the height of ±0.000 of 1-EC01-01): page X = u, Y = h, Z = -v;
  * positions and texture coordinates quantised to 16 bits (about 7 mm over the crop), textures downsized to
    MAX_TEX px, all base64 inside a small script: window.__qtwinSurvey(date, {...}).
A script file (not JSON) so that the page can load it with <script src> - that also works when the page is
opened straight from disk, where fetch() is blocked; the textures are data: URLs so WebGL may use them there too.

Usage: python export_survey_meshes.py <out dir> [date ...]
"""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from scan4d import ROOT, load_zones

SITE = ROOT / "work" / "site"
SCAN = ROOT / "work" / "scan4d"
MARGIN = 40.0        # m around the zones of interest
MAX_TEX = 4096


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def export(date, out_dir):
    run = json.loads((SCAN / f"{date}.json").read_text(encoding="utf-8"))
    th, tx, ty, z0 = run["T"]
    c, s = np.cos(th), np.sin(th)
    zones = load_zones()
    x0 = min(p.bounds[0] for _, _, p in zones) - MARGIN
    y0 = min(p.bounds[1] for _, _, p in zones) - MARGIN
    x1 = max(p.bounds[2] for _, _, p in zones) + MARGIN
    y1 = max(p.bounds[3] for _, _, p in zones) + MARGIN
    meta = json.loads((SITE / date / "meta.json").read_text())
    parts, ntri = [], 0
    for m in meta:
        P = np.fromfile(SITE / date / f"{m['name']}.pos", np.float32).reshape(-1, 3).astype(np.float64)
        I = np.fromfile(SITE / date / f"{m['name']}.idx", np.uint32).reshape(-1, 3)
        UV = np.fromfile(SITE / date / f"{m['name']}.uv", np.float32).reshape(-1, 2)
        inside = (P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)
        I = I[inside[I].all(1)]
        if not len(I):
            continue
        used = np.unique(I)
        remap = np.full(len(P), -1, np.int64)
        remap[used] = np.arange(len(used))
        I = remap[I].astype(np.uint32)
        P, UV = P[used], UV[used]
        dx, dy = P[:, 0] - tx, P[:, 1] - ty
        u = c * dx + s * dy
        v = -s * dx + c * dy
        page = np.column_stack([u, P[:, 2] - z0, -v])            # three.js X, Y, Z of the 4D page
        lo, hi = page.min(0), page.max(0)
        q = np.round((page - lo) / np.maximum(hi - lo, 1e-6) * 65535).astype(np.uint16)
        quv = np.round(np.clip(UV, 0, 1) * 65535).astype(np.uint16)
        im = Image.open(SITE / date / m["tex"]).convert("RGB")
        if max(im.size) > MAX_TEX:
            k = MAX_TEX / max(im.size)
            im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=82)
        parts.append(dict(lo=lo.round(4).tolist(), hi=hi.round(4).tolist(), pos=b64(q), uv=b64(quv), idx=b64(I),
                          tex="data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")))
        ntri += len(I)
    out = Path(out_dir) / f"{date}.js"
    out.write_text(f"window.__qtwinSurvey && window.__qtwinSurvey({json.dumps(date)}, {json.dumps(dict(parts=parts))});\n",
                   encoding="utf-8")
    print(f"{date}: {len(parts)} parts, {ntri:,} triangles, {out.stat().st_size / 1e6:.1f} MB -> {out}", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    dates = sys.argv[2:] or sorted(p.name for p in SITE.iterdir() if (p / "meta.json").exists())
    for d in dates:
        export(d, out_dir)


if __name__ == "__main__":
    main()
