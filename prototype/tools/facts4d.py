"""What is built on a survey date: per element of the 4D model, and counts per building and element type.

This is the "fact" layer. Every count is the number of element records behind it, so any number can be
opened down to the elements (ids) and the measurements that decided each one.

Sources of a state (field `source`):
  3d        - the survey mesh agrees with the element (scan4d.py, combined over all surveys by history4d.py)
  3d_support - not seen itself, but something built stands on it (history4d.infer_supports)
  photo     - the photo detector (photo4d.py), added later
  manual    - a person's decision on the review screen, added later; it overrides everything else

States on the date:
  built     - first seen built on or before the date
  absent    - the place was seen empty on this date or later (construction only adds, so empty later = empty now)
  unknown   - in a zone of interest but neither proven built nor seen empty
  conflict  - the surveys contradict each other, needs a look
Elements outside the zones of interest are not counted. Elements the scan cannot judge at all (earthworks,
rebar/formwork, thin layers) are counted as `not_checkable`.

The plan (schedule rows of the 4D model, smoothstep over [start, end]) is given only as a hint: `plan_expected`
is how many elements the schedule expects on the date. It never changes a state.

Usage: python facts4d.py [date ...]     default: every survey in history.json
Writes work/facts/<date>.json (schema "qtwin-fact/1").
"""
import datetime as dt
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from model4d import EXPORT, NAMES, elements

ROOT = Path(__file__).resolve().parent.parent
SCAN = ROOT / "work" / "scan4d"
OUT = ROOT / "work" / "facts"
SCHEMA = "qtwin-fact/1"

# Element keys of the 4D model grouped into the types that are counted (count_of_<type>).
CATEGORY = {
    "foundation": {"foot", "fm7", "fml", "fp1", "plate", "fbs"},
    "pedestal": {"ped"},
    "basement_wall": {"stm"},
    "column": {"colA", "colB", "colH", "colL", "col0", "col1", "col2", "lanpost"},
    "beam": {"beams", "beam", "lanbeam"},
    "brace": {"brace"},
    "truss": {"truss", "trussH"},
    "purlin": {"purl"},
    "portal": {"portal"},
    "slab": {"floor", "slab", "slab0", "slab1", "slab2", "slabs", "deck"},
    "core": {"core0", "core1", "core2", "stair"},
    "wall": {"wall", "wall1", "wall2", "wallE", "wallH", "wallL", "wallend", "wallpar", "brick"},
    "facade": {"fac", "facC", "facglass", "gates"},
    "roof": {"roof", "sroof", "lanroof", "lanside", "rins", "rmem"},
    "channel": {"chan", "pock", "trench"},
    "rebar": {"cage", "rebar", "mesh"},
    "formwork": {"form0", "form1", "form2"},
    "preparation": {"prep", "blind"},
}
CATEGORY_OF = {k: c for c, ks in CATEGORY.items() for k in ks}


def category_of(key):
    if key in CATEGORY_OF:
        return CATEGORY_OF[key]
    if key.startswith("fac"):            # facade panels by colour: facr7024, facr9010, ...
        return "facade"
    return "other"                       # equipment and the rest of the model parts
CATEGORY_RU = {
    "foundation": "фундаменты", "pedestal": "подколонники", "basement_wall": "стены подвала", "column": "колонны",
    "beam": "балки", "brace": "связи", "truss": "фермы", "purlin": "прогоны", "portal": "порталы", "slab": "плиты",
    "core": "ядра жёсткости", "wall": "стены", "facade": "фасад и ворота", "roof": "кровля",
    "channel": "каналы и приямки", "rebar": "арматура", "formwork": "опалубка", "preparation": "подготовка",
    "other": "оборудование и прочее",
}
STATES = ("built", "absent", "unknown", "conflict")
SCAN_FIELDS = ("support", "top", "seen", "below", "above", "nohit", "dmed")


def plan_at(row, date):
    """Planned share of a schedule row on a date (the platform's rule: smoothstep over [s, e])."""
    t = dt.date.fromisoformat(date)
    s, e = dt.date.fromisoformat(row["s"]), dt.date.fromisoformat(row["e"])
    if e <= s:
        return 1.0 if t >= s else 0.0
    x = min(max((t - s).days / (e - s).days, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def state_on(h, date):
    """State of one element on a date from its history over all surveys."""
    if h["status"] == "conflict":
        return "conflict"
    if h["first_built"] and h["first_built"] <= date:
        return "built"
    if h["last_absent"] and h["last_absent"] >= date:
        return "absent"
    return "unknown"


def zone_by_centre(e, T, corr):
    """Zone of an element the scan does not judge (no sample points): by its triangle centres."""
    from scan4d import to_survey, zone_of
    c = e["tris"].mean(1)
    return zone_of(to_survey(c, e["obj"], T, corr.get(e["obj"])))


def empty_counts():
    return dict(model=0, checked=0, built=0, absent=0, unknown=0, conflict=0, not_checkable=0, plan_expected=0.0)


def facts(date, hist=None, els=None, o=None):
    """The fact record of one survey date (a dict in the "qtwin-fact/1" schema)."""
    if hist is None:
        hist = json.loads((SCAN / "history.json").read_text(encoding="utf-8"))
    if els is None:
        els, o = elements()
    run = json.loads((SCAN / f"{date}.json").read_text(encoding="utf-8"))
    T, corr = run["T"], run["corr"]
    H = hist["elements"]
    rows = {r["num"]: r for r in o["data"]["rows"]}

    records = []
    for e in els:
        r = run["elements"].get(e["id"], {"state": "n/a"})
        if r["state"] == "outside":
            continue
        cat = category_of(e["key"])
        plan = [plan_at(rows[n], date) for n in e["rows"] if n in rows]
        rec = dict(id=e["id"], obj=e["obj"], key=e["key"], name=NAMES.get(e["key"], e["key"]), category=cat,
                   index=e["n"], rows=e["rows"], plan_share=round(max(plan), 3) if plan else None)
        h = H.get(e["id"])
        if r["state"] == "n/a" and h is None:
            zone = zone_by_centre(e, T, corr)
            if zone is None:
                continue
            rec.update(state="not_checkable", source=None, zone=zone, why=e["check"])
        else:
            st = state_on(h, date) if h else "unknown"
            rec.update(state=st, zone=r.get("zone"),
                       source=("3d_support" if h and h.get("inferred") and st == "built" else "3d"),
                       first_built=h["first_built"] if h else None, last_absent=h["last_absent"] if h else None,
                       history=h["obs"] if h else None, support=h["support"] if h else 0, against=h["against"] if h else 0,
                       scan=dict(state=r["state"], **{k: r[k] for k in SCAN_FIELDS if k in r}))
            if h and h.get("inferred"):
                rec["inferred"] = h["inferred"]
        records.append(rec)

    def add(c, rec):
        c["model"] += 1
        c["plan_expected"] += rec["plan_share"] or 0.0
        if rec["state"] == "not_checkable":
            c["not_checkable"] += 1
        else:
            c["checked"] += 1
            c[rec["state"]] += 1

    site = defaultdict(empty_counts)
    by_building = defaultdict(lambda: defaultdict(empty_counts))
    by_key = defaultdict(lambda: defaultdict(empty_counts))
    for rec in records:
        add(site[rec["category"]], rec)
        add(by_building[rec["obj"]][rec["category"]], rec)
        add(by_key[rec["obj"]][rec["key"]], rec)

    def rounded(d):
        return {k: (round(v, 1) if isinstance(v, float) else v) for k, v in d.items()}

    variables = {}
    for cat, c in sorted(site.items()):
        # None, not 0, where nothing of the type can be checked: "not measured" must not read as "none built".
        m = c["checked"] > 0
        variables[f"count_of_{cat}"] = c["built"] if m else None
        variables[f"count_of_{cat}_absent"] = c["absent"] if m else None
        variables[f"count_of_{cat}_unknown"] = c["unknown"] if m else None
        variables[f"count_of_{cat}_model"] = c["model"]
    return dict(
        schema=SCHEMA, date=date, surveys=hist["dates"],
        generated=dt.datetime.now().isoformat(timespec="seconds"),
        model=dict(file=Path(EXPORT).name, row_shift="v34", hall_shift="v35"),
        registration=dict(T=T, fit=run.get("fit"), corr=corr, notes=run.get("notes", {})),
        variables=variables,
        counts={cat: rounded(c) for cat, c in sorted(site.items())},
        by_building={obj: {cat: rounded(c) for cat, c in sorted(d.items())} for obj, d in sorted(by_building.items())},
        by_key={obj: {k: rounded(c) for k, c in sorted(d.items())} for obj, d in sorted(by_key.items())},
        elements=records,
    )


def print_summary(f):
    print(f"\n=== {f['date']} ===   (в зонах интереса; built / absent / unknown / conflict, не оценивается, план)")
    for cat, c in f["counts"].items():
        print(f"  {CATEGORY_RU.get(cat, cat):18s} модель {c['model']:5d}   есть {c['built']:5d}   пусто {c['absent']:5d}   "
              f"неизв. {c['unknown']:5d}   конфл. {c['conflict']:3d}   не оцен. {c['not_checkable']:5d}   план ≈{c['plan_expected']:.0f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    hist = json.loads((SCAN / "history.json").read_text(encoding="utf-8"))
    dates = sys.argv[1:] or hist["dates"]
    els, o = elements()
    OUT.mkdir(parents=True, exist_ok=True)
    for d in dates:
        f = facts(d, hist, els, o)
        (OUT / f"{d}.json").write_text(json.dumps(f, ensure_ascii=False, indent=1), encoding="utf-8")
        print_summary(f)
    print("\nwritten to", OUT)


if __name__ == "__main__":
    main()
