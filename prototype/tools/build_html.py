"""Bundle everything into one self-contained HTML file.

Embeds per survey date: geometry (positions quantised to uint16 inside the page bbox,
uv as uint16, uint32 indices; gzip) and repacked JPEG texture pages, all as base64;
plus zones and the change lists of every computed pair.

Usage: python build_html.py <out.html>
"""
import base64
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

import footprints

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "work" / "site"
out = Path(sys.argv[1])

blobs = []


def add_blob(data: bytes) -> str:
    bid = f"b{len(blobs)}"
    blobs.append((bid, base64.b64encode(data).decode("ascii")))
    return bid


pair_files = sorted((ROOT / "viewer" / "data").glob("changes_*.json"))
pairs = [json.loads(p.read_text(encoding="utf-8")) for p in pair_files]
used_dates = sorted({p["old"]["date"] for p in pairs} | {p["new"]["date"] for p in pairs})

dates = []
for d in used_dates:
    meta = json.loads((SITE / d / "meta.json").read_text())
    pages = []
    for m in meta:
        pos = np.fromfile(SITE / d / f"{m['name']}.pos", np.float32).reshape(-1, 3).astype(np.float64)
        uv = np.fromfile(SITE / d / f"{m['name']}.uv", np.float32).reshape(-1, 2)
        idx = np.fromfile(SITE / d / f"{m['name']}.idx", np.uint32)
        mn, mx = pos.min(0), pos.max(0)
        q = np.round((pos - mn) / np.maximum(mx - mn, 1e-9) * 65535).astype(np.uint16)
        quv = np.round(np.clip(uv, 0, 1) * 65535).astype(np.uint16)
        raw = q.tobytes() + quv.tobytes() + idx.astype(np.uint32).tobytes()
        geo = add_blob(gzip.compress(raw, 9))
        tex = add_blob((SITE / d / m["tex"]).read_bytes())
        pages.append(dict(name=m["name"], verts=len(pos), tris=len(idx) // 3,
                          bbox=[np.round(mn, 4).tolist(), np.round(mx, 4).tolist()], geo=geo, tex=tex))
    dates.append(dict(date=d, pages=pages))
    print(d, len(pages), "pages")

def snapshot_blob(path):
    """BEFORE | AFTER snapshot (snapshots.py), re-encoded smaller for embedding."""
    from io import BytesIO

    from PIL import Image
    im = Image.open(path)
    im = im.resize((768, round(im.height * 768 / im.width)), Image.LANCZOS)
    buf = BytesIO()
    im.save(buf, "JPEG", quality=80)
    return add_blob(buf.getvalue())


zones = json.loads((ROOT / "zones.json").read_text(encoding="utf-8"))["zones"]
manifest_pairs = []
for p in sorted(pairs, key=lambda p: (p["new"]["date"], p["old"]["date"])):
    o, n = p["old"]["date"], p["new"]["date"]
    span = (np.datetime64(n) - np.datetime64(o)).astype(int)
    label = "весь период" if (o, n) == (used_dates[0], used_dates[-1]) else ""
    changes = [{k: v for k, v in c.items()} for c in p["changes"]]
    # Clean outline + height range of every change (drawn as a prism instead of torn triangles).
    for c in changes:
        c["fp"] = footprints.footprint(c, o, n)
    # Words for every change from the 4D model and geometry (describe_changes.py, no AI) and the
    # BEFORE | AFTER top views of snapshots.py, keyed by the original change id.
    desc_file = ROOT / "viewer" / "data" / f"desc_{o}_{n}.json"
    desc = json.loads(desc_file.read_text(encoding="utf-8")) if desc_file.exists() else None
    snaps = ROOT / "work" / "snapshots" / f"{o}_{n}"
    for c in changes:
        d = desc and desc["labels"].get(str(c["id"]))
        if d:
            c["desc"] = {k: d[k] for k in ("title", "description", "category", "categoryName")}
        if (snaps / f"{c['id']}.jpg").exists():
            c["snap"] = snapshot_blob(snaps / f"{c['id']}.jpg")
    # Number real changes 1..n (largest first); equipment gets its own "Т" numbering.
    n_real = n_eq = 0
    for c in changes:
        if c["kind"] == "equipment":
            n_eq += 1
            c["id"] = f"Т{n_eq}"
        else:
            n_real += 1
            c["id"] = n_real
    manifest_pairs.append(dict(old=o, new=n, label=label, changes=changes,
                               descSource=desc and desc.get("source")))
# Consecutive pairs first (timeline order), then the longer comparisons.
manifest_pairs.sort(key=lambda p: (p["label"] != "", p["new"], p["old"]))
# Open on the latest consecutive pair.
default = next(i for i, p in enumerate(manifest_pairs) if p["old"] == used_dates[-2] and p["new"] == used_dates[-1])
manifest = dict(zones=zones, dates=dates, pairs=manifest_pairs, defaultPair=default)
# Scan vs 4D model: the element judgements of scan4d.py + history4d.py (same as the 4D page).
import fourd_scan_export  # noqa: E402

manifest["fourd"] = fourd_scan_export.load()

html = (ROOT / "viewer" / "template.html").read_text(encoding="utf-8")
data = [f'<script type="application/json" id="manifest">{json.dumps(manifest, ensure_ascii=False, separators=(",", ":"))}</script>']
data += [f'<script type="application/octet-stream" id="{bid}">{b64}</script>' for bid, b64 in blobs]
html = html.replace("<!--DATA-->", "\n".join(data))
# QazTWIN logo inline (sized by CSS).
logo = (ROOT / "viewer" / "assets" / "qaztwin.svg").read_text(encoding="utf-8")
logo = re.sub(r'\s(width|height)="[^"]*"', "", logo, count=2)
html = html.replace("<!--LOGO-->", logo)
out.write_text(html, encoding="utf-8")
print(out, f"{out.stat().st_size / 1e6:.1f} MB", len(manifest_pairs), "pairs", len(dates), "dates")
