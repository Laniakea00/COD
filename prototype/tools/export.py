"""Turn detected pieces into changes JSON for the viewer.

Pieces reference triangles of the original survey GLBs (by node name + triangle
index), so the viewer cuts them out of the already loaded models and keeps the
original texture. Added and removed pieces that overlap in plan are merged into
one "modified" change.

Usage: python export.py 04 07
"""
import json
import sys
from pathlib import Path

import numpy as np

from common import WORK, load_survey, pair_name

ROOT = Path(__file__).resolve().parent.parent
old_tag, new_tag = sys.argv[1], sys.argv[2]
z = np.load(WORK / f"changes_{pair_name(old_tag, new_tag)}.npz", allow_pickle=True)
zcfg = json.loads((ROOT / "zones.json").read_text(encoding="utf-8"))
zones = zcfg["zones"]

surveys = {"old": old_tag, "new": new_tag}
prims = {"old": load_survey(old_tag), "new": load_survey(new_tag)}
meta = {k: json.loads((WORK / v / "meta.json").read_text()) for k, v in surveys.items()}

pieces = []
for key, side, kind in (("added", "new", "added"), ("removed", "old", "removed"),
                        ("eq_added", "new", "equipment"), ("eq_removed", "old", "equipment")):
    P, Tr, Zn, D = z[f"{side}_prim"], z[f"{side}_tri"], z[f"{side}_zone"], z[f"{side}_dist"]
    for sel in z[key]:
        sel = np.asarray(sel, dtype=np.int64)
        corners = np.concatenate([prims[side][P[k]]["pos"][prims[side][P[k]]["idx"][Tr[k]]] for k in sel])
        parts = {}
        for k in sel:
            parts.setdefault(int(P[k]), []).append(int(Tr[k]))
        a, b, c = corners[0::3], corners[1::3], corners[2::3]
        area = float((0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)).sum())
        pieces.append(dict(
            kind=kind, side=side, zone=int(np.bincount(Zn[sel]).argmax()), area=area,
            lo=corners.min(0), hi=corners.max(0), shift=float(np.median(D[sel])),
            parts=[dict(side=side, node=meta[side][pi]["node"], tris=sorted(t)) for pi, t in parts.items()],
        ))

# Merge overlapping added/removed pieces (same place changed shape) -> "modified".
parent = list(range(len(pieces)))


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def overlap(p, q):
    w = min(p["hi"][0], q["hi"][0]) - max(p["lo"][0], q["lo"][0])
    h = min(p["hi"][1], q["hi"][1]) - max(p["lo"][1], q["lo"][1])
    if w <= 0 or h <= 0:
        return 0.0
    ap = (p["hi"][0] - p["lo"][0]) * (p["hi"][1] - p["lo"][1])
    aq = (q["hi"][0] - q["lo"][0]) * (q["hi"][1] - q["lo"][1])
    return w * h / max(min(ap, aq), 1e-6)


for i, p in enumerate(pieces):
    for j, q in enumerate(pieces):
        if i < j and {p["kind"], q["kind"]} == {"added", "removed"} and overlap(p, q) > 0.5:
            parent[find(i)] = find(j)

groups = {}
for i in range(len(pieces)):
    groups.setdefault(find(i), []).append(pieces[i])

changes = []
for g in groups.values():
    kinds = {p["kind"] for p in g}
    kind = "modified" if len(kinds) > 1 else kinds.pop()
    lo = np.min([p["lo"] for p in g], 0)
    hi = np.max([p["hi"] for p in g], 0)
    zone = zones[max(g, key=lambda p: p["area"])["zone"]]
    changes.append(dict(
        kind=kind, zone=zone["id"], zoneName=zone["name"],
        areaAdded=round(sum(p["area"] for p in g if p["side"] == "new"), 1),
        areaRemoved=round(sum(p["area"] for p in g if p["side"] == "old"), 1),
        shift=round(float(np.median([p["shift"] for p in g])), 2),
        height=round(float(hi[2] - lo[2]), 1),
        bbox=[np.round(lo, 2).tolist(), np.round(hi, 2).tolist()],
        parts=[part for p in g for part in p["parts"]],
    ))

changes.sort(key=lambda c: -(c["areaAdded"] + c["areaRemoved"]))
for i, c in enumerate(changes, 1):
    c["id"] = i

# Sanity values so the viewer can check that its triangle order matches ours.
check = {}
for side in ("old", "new"):
    p = prims[side][0]
    check[side] = dict(node=meta[side][0]["node"], tris=int(len(p["idx"])), firstTri=np.round(p["pos"][p["idx"][0]], 3).tolist())

out = dict(
    old=dict(tag=old_tag, date=Path(old_tag).name),
    new=dict(tag=new_tag, date=Path(new_tag).name),
    zones=zones,
    check=check,
    changes=changes,
)
dst = ROOT / "viewer" / "data" / f"changes_{pair_name(old_tag, new_tag)}.json"
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
from collections import Counter
print(dst, len(changes), Counter(c["kind"] for c in changes), round(dst.stat().st_size / 1024), "KB")
