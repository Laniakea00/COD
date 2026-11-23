"""Words for every raw scan change of detect.py, from the 4D model and geometry only (no image or language models).

Replaces the VLM descriptions of label.py. For each change of viewer/data/changes_<old>_<new>.json:
  * the model elements its surface lies on (survey frame of the new date, scan4d registration), grouped by
    building and element type, with how many of them first appeared in this interval (history4d.py);
  * otherwise ground works with cut / fill volumes (footprints.py);
  * otherwise "not in the model" - to be looked at by a person;
  * changes the detector's colour / size rules called machinery stay "техника или материалы".
Output: viewer/data/desc_<old>_<new>.json  {"source": ..., "labels": {change id: {...}}}

Usage: python describe_changes.py [old new]      default: every pair with a changes file
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import footprints
from changes4d import obj_names
from model4d import NAMES, axis_namer
from scan4d import WALL_KEYS, prepare_elements, to_survey

ROOT = Path(__file__).resolve().parent.parent
VIEW = ROOT / "viewer" / "data"
SCAN = ROOT / "work" / "scan4d"
NEAR = 1.0        # m: a change triangle within this of a model element's surface lies on that element
ON_MODEL = 0.3    # share of the change's triangles on model elements to call it a change of the model
MIN_HITS = 2      # triangles needed to list an element as touched
NAMES = dict(NAMES, stair="лестничные башни")
SOURCE = "4D-модель + геометрия съёмок (без ИИ)"


def ru(n, one, few, many):
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def ddmm(d):
    return ".".join(reversed(d.split("-")[1:]))


class Model:
    """Model element sample points in the survey frame of one date, with owner index."""

    def __init__(self, prepared, run):
        T, corr = run["T"], run["corr"]
        self.els = [e for e in prepared if e.get("shape")]
        pts = [to_survey(e["pts"], e["obj"], T, corr.get(e["obj"])) for e in self.els]
        self.owner = np.concatenate([[i] * len(p) for i, p in enumerate(pts)])
        self.tree = cKDTree(np.concatenate(pts))

    def touched(self, xyz):
        """For points xyz: (share of points on any element, Counter element index -> points on it)."""
        d, j = self.tree.query(xyz, k=1, distance_upper_bound=NEAR)
        ok = np.isfinite(d)
        return float(ok.mean()) if len(ok) else 0.0, Counter(self.owner[j[ok]].tolist())


def describe(c, old, new, model, hist, names, axis):
    if c["kind"] == "equipment":
        a = max(c["areaAdded"], c["areaRemoved"])
        return dict(title="Техника или материалы", category="equipment", categoryName="техника / материалы",
                    description=f"По цвету и форме похоже на технику или временно сложенный материал "
                                f"(~{a:.0f} м², высота {c['height']:.1f} м). В выполнение не входит.")
    T = footprints._change_triangles(c, old, new)
    allT = np.concatenate([T["old"], T["new"]])
    if not len(allT):
        return None
    share, hits = model.touched(allT.mean(1))
    # Ground works first: the sand backfill of the AF halls lies between the footings and would read as
    # "footings changed" (survey 16.11, change #1 of 11.11 -> 16.11).
    fp = footprints.footprint(c, old, new)
    if fp and fp["ground"]:
        fill = sum(p["vol"] for p in fp["parts"] if p["sign"] == "fill")
        cut = -sum(p["vol"] for p in fp["parts"] if p["sign"] == "cut")
        area = sum(p["area"] for p in fp["parts"])
        objs = Counter(model.els[i]["obj"] for i, n in hits.items() for _ in range(n))
        obj = objs.most_common(1)[0][0] if objs and share >= ON_MODEL else None
        if obj and "-AF" in obj and fill > cut:
            return dict(title=f"{obj}: засыпка песком", category="earthworks", categoryName="земляные работы",
                        description=f"Подъём грунта между фундаментами корпуса {names.get(obj, obj)}: насыпано "
                                    f"{fill:.0f} м³, вынуто {cut:.0f} м³ на площади {area:.0f} м² (разность поверхностей "
                                    f"{ddmm(old)} и {ddmm(new)}). Засыпки в 4D-модели нет; её доля считается sand4d.py.",
                        fill=round(fill, 1), cut=round(cut, 1))
        kind = "отсыпка" if fill > cut else "выемка"
        where = f" у {obj}" if obj else ""
        return dict(title=f"Земляные работы{where}: {kind}", category="earthworks", categoryName="земляные работы",
                    description=f"Изменение рельефа: насыпано {fill:.0f} м³, вынуто {cut:.0f} м³ на площади {area:.0f} м² "
                                f"(разность поверхностей {ddmm(old)} и {ddmm(new)}).",
                    fill=round(fill, 1), cut=round(cut, 1))
    if share >= ON_MODEL:
        els = [model.els[i] for i, n in hits.items() if n >= MIN_HITS] or [model.els[i] for i, _ in hits.most_common(3)]
        walls = [e for e in els if e["key"] in WALL_KEYS]
        els = [e for e in els if e["key"] not in WALL_KEYS] or els
        by_obj = defaultdict(lambda: defaultdict(list))
        for e in els:
            by_obj[e["obj"]][NAMES.get(e["key"], e["key"])].append(e)
        lines, appeared, score = [], 0, Counter()
        for obj, keys in sorted(by_obj.items(), key=lambda kv: -sum(len(v) for v in kv[1].values())):
            parts = []
            for name, lst in sorted(keys.items(), key=lambda kv: -len(kv[1])):
                new_here = sum(1 for e in lst if (h := hist.get(e["id"])) and h["first_built"]
                               and old < h["first_built"] <= new)
                appeared += new_here
                score[(obj, name)] = (new_here, len(lst))
                where = sorted({w for e in lst if (w := axis(e)) and "/" in w})
                txt = f"{name} — {len(lst)}"
                if new_here:
                    txt += f" (появилось по съёмке: {new_here})"
                if where and len(where) <= 4:
                    txt += f", оси {', '.join(where)}"
                parts.append(txt)
            lines.append(f"{names.get(obj, obj)}: " + "; ".join(parts) + ".")
        wall_note = ""
        if walls and len(walls) < len(els) + len(walls):
            wall_note = (" " + f"Ещё {len(walls)} {ru(len(walls), 'стеновая панель', 'стеновые панели', 'стеновых панелей')} "
                         f"в той же плоскости — обшивку по сетке съёмки определить нельзя.")
        main_obj, top = max(score, key=lambda k: score[k])
        n_new = score[(main_obj, top)][0]
        if n_new:
            what = f"построено {n_new} шт."
        else:
            what = {"added": "новая поверхность", "removed": "исчезла поверхность",
                    "modified": "поверхность изменилась"}.get(c["kind"], "поверхность изменилась")
        title = f"{main_obj}: {top} — {what}"
        desc = (f"{round(share * 100)}% поверхности изменения лежит на элементах 4D-модели. " + " ".join(lines)
                + (f" Из них по истории съёмок впервые построено между {ddmm(old)} и {ddmm(new)}: {appeared}." if appeared
                   else " Новых элементов модели в этом интервале нет: сами элементы не появлялись и не исчезали, "
                        "изменилась поверхность на них или рядом — опалубка, арматура, леса, бетонирование, материал "
                        "на перекрытии.") + wall_note)
        return dict(title=title, category="model", categoryName="элементы модели", description=desc,
                    onModel=round(share, 2), appeared=appeared,
                    elements=[e["id"] for e in els][:200])
    a = c["areaAdded"] + c["areaRemoved"]
    what = {"added": "появилось", "removed": "исчезло", "modified": "изменилось"}.get(c["kind"], "изменилось")
    return dict(title=f"Вне модели: {what}", category="outside", categoryName="нет в модели",
                description=f"На этом месте в 4D-модели элементов нет ({round(share * 100)}% поверхности на модели). "
                            f"{what.capitalize()} ~{a:.0f} м², высота {c['height']:.1f} м. Проверить вручную: "
                            f"временное сооружение, материал или объект, которого нет в модели.")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 2:
        pairs = [(sys.argv[1], sys.argv[2])]
    else:
        pairs = [tuple(p.stem.split("_")[1:]) for p in sorted(VIEW.glob("changes_*.json"))]
    H = json.loads((SCAN / "history.json").read_text(encoding="utf-8"))
    hist = H["elements"]
    prepared = prepare_elements()
    from model4d import elements
    _, o = elements()
    names, axis = obj_names(o), axis_namer(o)
    models = {}
    for old, new in pairs:
        if new not in models:
            models[new] = Model(prepared, json.loads((SCAN / f"{new}.json").read_text(encoding="utf-8")))
        pair = json.loads((VIEW / f"changes_{old}_{new}.json").read_text(encoding="utf-8"))
        labels = {}
        for c in pair["changes"]:
            d = describe(c, old, new, models[new], hist, names, axis)
            if d:
                labels[str(c["id"])] = d
        cats = Counter(d["category"] for d in labels.values())
        out = dict(source=SOURCE, old=old, new=new, labels=labels, counts=dict(cats))
        (VIEW / f"desc_{old}_{new}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(old, new, len(labels), dict(cats))


if __name__ == "__main__":
    main()
