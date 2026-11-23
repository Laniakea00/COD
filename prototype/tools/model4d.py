"""The 4D design model of the platform as individual elements, ready to compare with the drone surveys.

Source: the platform's 4D export (format "qtwin-cod4d": geometries + parts + instanced items, three.js frame,
Y up, X = u along the rows, Z = -v). Every item becomes one element: its triangles in the model plan frame
(u, v, h; h from the building's own ±0.000), its schedule rows and what kind of evidence a drone survey can
give for it.

Corrections applied on top of the export (the export was taken from 4D v33), so the elements match 4D v35:
  * ROW_SHIFT: the energy-centre rows moved to their positions per КЖ (4D v34, checked against the surveys);
  * HALL_SHIFT: the computing halls moved to where they are built (4D v35, from the surveys);
  * ABS0: absolute elevation of each building's ±0.000 per the drawings — the model itself is flat.

Usage: python model4d.py [export.json]     prints a summary of the elements
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXPORT = ROOT / "data" / "cod4d_v33.json"

# 4D v34: rows of energy centres per КЖ coordinates (north row v0 73.5 -> 81.55, south -60 -> -67.46).
ROW_SHIFT = {**{o: 8.05 for o in ("1-EC01-01", "1-EC01-02", "1-EC02-01", "1-EC02-02")},
             **{o: -7.46 for o in ("1-EC01-03", "1-EC01-04", "1-EC02-03", "1-EC02-04")}}
# 4D v35: computing halls where they are built (foundations fit all 7 surveys 25.10-16.11 with this shift,
# spread 0.1 m); their dry-cooler rows move with them in the page. (du along the rows, dv across), m.
HALL_SHIFT = {"1-AF01": (28.33, 0.35), "1-AF02": (28.33, 0.35)}
# ±0.000 of every building as an absolute (Baltic) elevation, from the КЖ notes and the master plan.
ABS0 = {"1-EC01-01": 169.60, "1-EC01-02": 169.35, "1-EC02-01": 169.10, "1-EC02-02": 168.85,
        "1-EC01-03": 169.25, "1-EC01-04": 169.00, "1-EC02-03": 168.75, "1-EC02-04": 168.50,
        "1-AF01": 169.35, "1-AF02": 169.10, "1-AD01": 170.10, "1-SG-01": 169.45, "1-SG-02": 163.95}
# Fuel stores serve their row; take the elevation of the nearest energy centre.
ABS0.update({"ТХ-1 (EC01-01,02)": 169.60, "ТХ-2 (EC01-03,04)": 169.25,
             "ТХ-1 (EC02-01,02)": 169.10, "ТХ-2 (EC02-03,04)": 168.75})

# What a drone survey can say about an element (layers of the export).
LAYER_CHECK = {"found": "structure", "frame": "structure", "env": "envelope", "pads": "earthworks"}
THIN = 0.15           # m: thinner layers (blinding, membranes, finishes) are not separable from the scan noise
EARTH_KEYS = {"fill", "grav", "sand", "pit", "pitfloor", "lid"}      # judged by ground height change, not as elements
# Rebar cages and formwork occupy the same volume as the concrete that follows: geometry cannot tell them apart.
SAME_VOLUME_KEYS = {"cage", "rebar", "mesh", "form0", "form1", "form2", "stock"}
NAMES = {  # Russian names of element keys used in the reports
    "foot": "фундаменты", "ped": "подколонники", "fm7": "фундамент Фм-7", "fml": "ленточный фундамент",
    "fp1": "фундамент Фп-1", "stm": "стены подвала", "chan": "кабельные каналы", "pock": "приямки",
    "cage": "арматурные каркасы", "rebar": "армирование", "mesh": "арматурная сетка", "floor": "плита пола",
    "slab": "плита", "slab0": "перекрытие 1 эт.", "slab1": "перекрытие 2 эт.", "slab2": "перекрытие тех. эт.",
    "slabs": "плиты перекрытия", "fbs": "блоки ФБС", "plate": "фундаментная плита", "trench": "траншеи",
    "colA": "колонны К1/К2", "colB": "колонны К3/ТФ1", "colH": "колонны зала", "colL": "колонны боковых зон",
    "col0": "колонны 1 яруса", "col1": "колонны 2 яруса", "col2": "колонны 3 яруса", "beams": "балки",
    "beam": "балки", "brace": "связи", "truss": "фермы", "trussH": "фермы зала", "purl": "прогоны",
    "deck": "настил антресоли", "core0": "ядро 1 яруса", "core1": "ядро 2 яруса", "core2": "ядро 3 яруса",
    "lanbeam": "балки фонаря", "lanpost": "стойки фонаря", "portal": "порталы", "roof": "кровля",
    "sroof": "кровля боковых зон", "lanroof": "кровля фонаря", "lanside": "борта фонаря", "rins": "утеплитель кровли",
    "rmem": "мембрана кровли", "wall": "стены", "wall1": "стены", "wall2": "стены", "wallE": "торцевые стены",
    "wallH": "стены зала", "wallL": "стены боковых зон", "wallend": "торцевые стены", "wallpar": "парапет",
    "gates": "ворота", "fac": "фасад", "facC": "фасад", "facglass": "остекление", "brick": "кладка",
    "canopy": "козырёк", "apron": "отмостка", "form0": "опалубка 1 яр.", "form1": "опалубка 2 яр.",
    "form2": "опалубка 3 яр.", "stock": "металл на складе", "base": "основание", "bld": "здание", "tank": "резервуар",
}


def load_export(path=EXPORT):
    o = json.loads(Path(path).read_text(encoding="utf-8"))
    if o.get("format") != "qtwin-cod4d":
        raise ValueError(f"{path}: not a qtwin-cod4d export")
    return o


def base_geometries(o):
    """Triangles (n, 3, 3) of every base geometry, in its own local frame."""
    raw = base64.b64decode(o["bin"])
    out = []
    for g in o["geoms"]:
        if "i" not in g and g["v"] % 3:          # line geometry (outlines), no surface
            out.append(None)
            continue
        pos = np.frombuffer(raw, np.float32, g["v"] * 3, g["pos"]).reshape(-1, 3).astype(np.float64)
        idx = (np.frombuffer(raw, np.uint32, g["i"], g["idx"]).reshape(-1, 3) if "i" in g
               else np.arange(g["v"]).reshape(-1, 3))
        out.append(pos[idx])
    return out


def euler_xyz(rx, ry, rz):
    """three.js Euler 'XYZ' rotation matrix."""
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    X = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return X @ Y @ Z


def elements(path=EXPORT):
    """All items of the buildings as elements: dict(id, obj, key, name, stage, layer, check, rows, part, n,
    tris (k, 3, 3) in plan frame (u, v, h), lo/hi bounds, thickness)."""
    o = load_export(path)
    geoms = base_geometries(o)
    els = []
    for pi, p in enumerate(o["parts"]):
        if not p.get("items"):
            continue
        W = np.array(p["world"], float).reshape(4, 4).T          # three.js stores column-major
        check = LAYER_CHECK.get(p["layer"], "hidden")
        du, dv = HALL_SHIFT.get(p["obj"], (0.0, 0.0))
        dv += ROW_SHIFT.get(p["obj"], 0.0)
        base = geoms[p["geom"]]
        if base is None:
            continue
        for k, it in enumerate(p["items"]):
            x, y, z, rx, ry, rz, sx, sy, sz = it[:9]
            M = euler_xyz(rx, ry, rz) * np.array([sx, sy, sz])
            t = base @ M.T + np.array([x, y, z])
            t = t @ W[:3, :3].T + W[:3, 3]
            uvh = np.stack([t[..., 0] + du, -t[..., 2] + dv, t[..., 1]], -1)   # three (X, Y, Z) -> plan (u, v, h)
            lo, hi = uvh.reshape(-1, 3).min(0), uvh.reshape(-1, 3).max(0)
            thick = float(np.sort(hi - lo)[0])
            c = check
            if p["key"] in EARTH_KEYS:
                c = "earthworks"
            elif p["key"] in SAME_VOLUME_KEYS:
                c = "hidden"
            elif c in ("structure", "envelope") and thick < THIN:
                c = "thin"
            els.append(dict(id=f"{pi}:{k}", obj=p["obj"], key=p["key"], name=NAMES.get(p["key"], p["key"]),
                            stage=p["stage"], layer=p["layer"], check=c, rows=p["rows"], part=pi, n=k,
                            a=p.get("a"), b=p.get("b"), inv=p.get("inv"), count=len(p["items"]),
                            tris=uvh, lo=lo, hi=hi, thick=thick))
    return els, o


# Energy centres: axes 1..10 from the west (spans 6.7, 5.3, 6 ... - the uneven first spans fit the scanned
# columns only this way round), rows А..Ж across (КЖ/КМ). Other buildings: no verified axis numbering here.
EC_ROWS = "АБВГДЕЖ"


def axis_namer(o):
    """Function element -> place in the building's grid of axes, as written on the drawings.
    Only for grids confirmed by drawings and scan (energy centres); other buildings get metres from the
    building's west and north edges instead of guessed axis names."""
    objs = {ob["id"]: ob for ob in o["data"]["objs"]}

    def pos(vals, x, names):
        k = int(np.argmin(np.abs(vals - x)))
        if abs(vals[k] - x) <= 0.7:
            return names[k]
        k = int(np.searchsorted(vals, x))
        if 0 < k < len(vals):
            return f"{names[k - 1]}–{names[k]}"
        return None

    def name(e):
        ob = objs.get(e["obj"])
        c = (e["lo"] + e["hi"]) / 2
        if not ob or "grid" not in ob:
            return None
        u0, v0 = ob["u0"], ob["v0"] + ROW_SHIFT.get(ob["id"], 0.0)
        if ob["type"] == "ec":
            ax = u0 + np.concatenate([[0], np.cumsum(ob["grid"])])
            d = np.concatenate([[0], np.cumsum(ob["cross"])])
            rows = (v0 + ob["W"] - d) if ob.get("mir") else (v0 + d)
            order = np.argsort(rows)
            a = pos(ax, c[0], [str(i + 1) for i in range(len(ax))])
            r = pos(rows[order], c[1], [EC_ROWS[i] for i in order])
        else:
            return f"{c[0] - ob['u0']:.1f} м от западной стены, {ob['v0'] + ob['W'] - c[1]:.1f} м от северной (по модели)"
        if a and r:
            return f"{a}/{r}"
        return f"ось {a}" if a else (f"ряд {r}" if r else None)

    return name


def sample(tris, step):
    """Points on the triangles, about one per step² of area (at least one per triangle: its centroid)."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.clip(np.ceil(area / step ** 2).astype(int), 1, 4000)
    rep = np.repeat(np.arange(len(tris)), n)
    rng = np.random.default_rng(len(tris))
    r1, r2 = rng.random(len(rep)), rng.random(len(rep))
    s = np.sqrt(r1)
    w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    return np.einsum("nk,nkd->nd", w, tris[rep])


if __name__ == "__main__":
    from collections import Counter
    sys.stdout.reconfigure(encoding="utf-8")
    els, o = elements(sys.argv[1] if len(sys.argv) > 1 else EXPORT)
    print(len(els), "elements")
    print(Counter(e["check"] for e in els))
    by = Counter((e["obj"], e["check"]) for e in els)
    for obj in dict.fromkeys(e["obj"] for e in els):
        print(f"  {obj:22}", {c: by[(obj, c)] for c in ("structure", "envelope", "thin", "earthworks", "hidden") if by[(obj, c)]})
    e = next(e for e in els if e["obj"] == "1-EC01-01" and e["key"] == "colA")
    print("example", e["obj"], e["key"], e["rows"], "lo", e["lo"].round(2), "hi", e["hi"].round(2))
