"""Pack the scan-vs-4D results (fourd.py) for the viewer: element geometry in survey
coordinates as line segments, plus a status per element for every checked survey date.

Status codes: 2 built, 1 partly visible, 0 not found, -1 not checkable from the mesh
(trusses and purlins are not reconstructed by photogrammetry; they need the drone photos).
"""
import json

import numpy as np

from fourd_model import DECK_H, OBJS, OUT, axes_u, roof_y, state, v_of

NAMES = {"1-EC01-01": "Энергоцентр №1", "1-EC01-02": "Энергоцентр №2",
         "1-EC01-03": "Энергоцентр №3", "1-EC01-04": "Энергоцентр №4"}
KIND_RU = {"col": "колонна", "truss": "ферма", "purl": "прогоны", "roof": "кровля", "floor": "плита пола",
           "deck": "профлист перекрытия"}
CHECKABLE = {"col", "floor", "roof", "deck"}
ROWS_RU = "АБВГДЕЖ"


def segments(o, kind, idx):
    """Line segments (plan u, v, height) drawing one element."""
    ax = axes_u(o)
    if kind == "col":
        a, r = idx.split("/")
        i, d = int(a) - 1, [0, 4, 8, 12.5, 17.5, 22.5, 27.5][ROWS_RU.index(r)]
        main = r in "АГЖ" or i in (0, len(ax) - 1)
        top = float(roof_y(d)) - 0.3 if main else 5.8
        v = float(v_of(o, d))
        return [((ax[i], v, 0.0), (ax[i], v, top))]
    if kind == "truss":
        u = ax[idx]
        ds = [0, 12.5, 27.5]
        segs = [((u, float(v_of(o, 0)), 9.75), (u, float(v_of(o, 27.5)), 9.75))]
        segs += [((u, float(v_of(o, a)), float(roof_y(a))), (u, float(v_of(o, b)), float(roof_y(b)))) for a, b in zip(ds, ds[1:])]
        segs += [((u, float(v_of(o, d)), 9.75), (u, float(v_of(o, d)), float(roof_y(d)))) for d in ds]
        return segs
    if kind == "purl":
        pd = list(np.arange(0, 9.01, 1.5)) + list(np.arange(16.5, 27.01, 1.5))
        return [((ax[idx], float(v_of(o, d)), float(roof_y(d))), (ax[idx + 1], float(v_of(o, d)), float(roof_y(d)))) for d in pd]
    if kind in ("roof", "floor", "deck"):
        a, b = ax[idx] + 0.3, ax[idx + 1] - 0.3
        if kind in ("floor", "deck"):
            h, d0 = (0.05, 0.3) if kind == "floor" else (DECK_H, 4.6)
            v0, v1 = float(v_of(o, d0)), float(v_of(o, 27.2))
            c = [(a, v0, h), (b, v0, h), (b, v1, h), (a, v1, h)]
            return [(c[k], c[(k + 1) % 4]) for k in range(4)]
        segs = []
        for d0, d1 in ((0, 12.5), (12.5, 27.5)):
            p = [(a, float(v_of(o, d0)), float(roof_y(d0)) + 0.1), (b, float(v_of(o, d0)), float(roof_y(d0)) + 0.1),
                 (b, float(v_of(o, d1)), float(roof_y(d1)) + 0.1), (a, float(v_of(o, d1)), float(roof_y(d1)) + 0.1)]
            segs += [(p[k], p[(k + 1) % 4]) for k in range(4)]
        return segs
    return []


def to_survey(T, p):
    th, tx, ty, z0 = T
    u, v, h = p
    c, s = np.cos(th), np.sin(th)
    return [round(c * u - s * v + tx, 2), round(s * u + c * v + ty, 2), round(h + z0, 2)]


def code(e):
    if e["kind"] not in CHECKABLE:
        return -1
    return {"есть": 2, "частично": 1, "нет": 0}[state(e["present"])]


def load():
    """Manifest block for the viewer, or None when fourd.py has not been run."""
    files = sorted(OUT.glob("elements_*.json"))
    if not files:
        return None
    runs = {f.stem.split("_", 1)[1]: json.loads(f.read_text(encoding="utf-8")) for f in files}
    latest = runs[max(runs)]
    els, states = [], {d: [] for d in runs}
    by_date = {d: {(e["obj"], e["kind"], str(e["idx"])): e for e in r["elements"]} for d, r in runs.items()}
    for e in latest["elements"]:
        o = OBJS[e["obj"]]
        T = latest["transforms"][e["obj"]]
        segs = [to_survey(T, a) + to_survey(T, b) for a, b in segments(o, e["kind"], e["idx"])]
        label = f"{KIND_RU[e['kind']]} {e['idx'] if e['kind'] == 'col' else ''}".strip()
        if e["kind"] == "truss":
            label = f"ферма по оси {e['idx'] + 1}"
        elif e["kind"] in ("purl", "roof", "floor", "deck"):
            label = f"{KIND_RU[e['kind']]}, пролёт {e['idx'] + 1}–{e['idx'] + 2}"
        els.append(dict(o=e["obj"], k=e["kind"], label=label, segs=segs))
        key = (e["obj"], e["kind"], str(e["idx"]))
        for d in runs:
            r = by_date[d].get(key)
            states[d].append(code(r) if r else -1)
    return dict(objs=[dict(id=k, name=NAMES[k]) for k in OBJS], elements=els, states=states)
