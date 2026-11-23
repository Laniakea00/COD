"""The "4D-сверка по проекту" panel of COD changes.html from scan4d.py + history4d.py (the same element
judgements as the 4D page), instead of the older fourd.py that covered only energy centres.

Per element: a simple shape in survey coordinates (columns as vertical bars, beams as bars along their long
side, footings / slabs / roofs as their top rectangle) and a status for every survey date:
  2 built (history4d: first built on or before the date), 1 partly (scan4d "partial" on that date),
  0 judged empty on that date, -1 not judged (hidden, unsure, outside the zones, not checkable).
"""
import json
from pathlib import Path

import numpy as np

from changes4d import obj_names
from model4d import NAMES, axis_namer, elements
from scan4d import to_survey

ROOT = Path(__file__).resolve().parent.parent
SCAN = ROOT / "work" / "scan4d"

KIND = {}
for k in ("foot", "ped", "fm7", "fml", "fp1", "plate", "stm", "fbs"):
    KIND[k] = "found"
for k in ("colA", "colB", "colH", "colL", "col0", "col1", "col2", "lanpost", "stair"):
    KIND[k] = "col"
for k in ("beams", "beam", "brace", "truss", "trussH", "purl", "lanbeam"):
    KIND[k] = "beam"
for k in ("floor", "slab", "slab0", "slab1", "slab2", "slabs", "deck"):
    KIND[k] = "slab"
for k in ("roof", "sroof", "lanroof", "rmem", "rins"):
    KIND[k] = "roof"
PLANE = {"found", "slab", "roof"}
NOT_JUDGED = {"n/a", "outside"}


def shape(e, kind, obj, T, corr):
    lo, hi = e["lo"], e["hi"]
    c = (lo + hi) / 2
    if kind == "col":
        pts = np.array([[c[0], c[1], lo[2]], [c[0], c[1], hi[2]]])
    elif kind == "beam":
        z = hi[2] - 0.1
        pts = (np.array([[lo[0], c[1], z], [hi[0], c[1], z]]) if hi[0] - lo[0] >= hi[1] - lo[1]
               else np.array([[c[0], lo[1], z], [c[0], hi[1], z]]))
    else:
        z = hi[2]
        pts = np.array([[lo[0], lo[1], z], [hi[0], lo[1], z], [hi[0], hi[1], z], [lo[0], hi[1], z]])
    p = np.round(to_survey(pts, obj, T, corr), 2).tolist()
    if kind in PLANE:
        return [p[k] + p[(k + 1) % 4] for k in range(4)]
    return [p[0] + p[1]]


def load():
    H = json.loads((SCAN / "history.json").read_text(encoding="utf-8"))
    dates, hist = H["dates"], H["elements"]
    runs = {d: json.loads((SCAN / f"{d}.json").read_text(encoding="utf-8")) for d in dates}
    last = runs[dates[-1]]
    els_all, o = elements()
    names, axis = obj_names(o), axis_namer(o)
    # Buildings with anything judged on any survey, in the model's order.
    judged = {e["obj"] for e in els_all if e["key"] in KIND and any(
        runs[d]["elements"].get(e["id"], {}).get("state", "n/a") not in NOT_JUDGED for d in dates)}
    out, states = [], {d: [] for d in dates}
    for e in els_all:
        kind = KIND.get(e["key"])
        if not kind or e["obj"] not in judged:
            continue
        h = hist.get(e["id"], {})
        T, corr = last["T"], last["corr"].get(e["obj"])
        where = axis(e)
        label = NAMES.get(e["key"], e["key"]) + (f" {where}" if where and "/" in where else "")
        out.append(dict(o=e["obj"], k=kind, label=label, segs=shape(e, kind, e["obj"], T, corr)))
        for d in dates:
            st = runs[d]["elements"].get(e["id"], {}).get("state", "n/a")
            fb = h.get("first_built")
            if st == "partial":
                code = 1
            elif fb and fb <= d:
                code = 2
            elif st == "absent":
                code = 0
            else:
                code = -1
            states[d].append(code)
    order = list(dict.fromkeys(e["o"] for e in out))
    objs = [dict(id=i, name=names.get(i, i).replace(i, "").strip() or i) for i in order]
    return dict(objs=objs, elements=out, states=states, source="scan4d + history4d")


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    m = load()
    print(len(m["elements"]), "elements,", len(m["objs"]), "buildings:", [x["id"] for x in m["objs"]])
    d = max(m["states"])
    from collections import Counter
    for ob in m["objs"]:
        idx = [i for i, e in enumerate(m["elements"]) if e["o"] == ob["id"]]
        c = Counter((m["elements"][i]["k"], m["states"][d][i]) for i in idx)
        print(ob["id"], ob["name"], dict(sorted(c.items())))
