"""What changed between two surveys, in words, from geometry only (no image or language models).

Sources:
  * history4d.py  - per element of the 4D model: when it appeared (agrees with all surveys at once)
  * detect.py     - raw geometric changes of the scan (viewer/data/changes_<old>_<new>.json), to catch what
                    the model does not contain: ground works (cut / fill volumes), material, unknown objects
Output: work/scan4d/report_<old>_<new>.json and .md (Russian), with
  1. elements that appeared, by building and type, with totals;
  2. progress per schedule row: built share from the scan vs the planned share on the survey date;
  3. where the model disagrees with the site: building shifts, likely extra model elements, conflicts;
  4. changes outside the model: ground works with volumes, everything else listed for a manual look;
  5. coverage: how much of the model the surveys can judge at all.

Usage: python changes4d.py [old new]          default: the last two surveys
"""
import datetime as dt
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from model4d import EXPORT, NAMES, elements

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "work" / "scan4d"
VIEW = ROOT / "viewer" / "data"
# Thin steel members: the mesh reconstructs them worse than columns and slabs (lantern posts disagreed with the
# manual fact of 11.11) - reported, but marked for a check on the photos.
LOW_CONFIDENCE = {"lanpost", "lanbeam", "beams", "beam", "brace", "purl", "truss", "trussH"}


def ddmm(d):
    return ".".join(reversed(d.split("-")[1:]))


def plan_at(row, date):
    """Planned share of a schedule row on a date (the platform's rule: smoothstep over [s, e])."""
    t = dt.date.fromisoformat(date)
    s, e = dt.date.fromisoformat(row["s"]), dt.date.fromisoformat(row["e"])
    if e <= s:
        return 1.0 if t >= s else 0.0
    x = min(max((t - s).days / (e - s).days, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def obj_names(o):
    sec = {s["id"]: s["name"] for s in o["data"]["secs"]}
    return {ob["id"]: f"{ob['id']} {sec.get(ob['sec'], '')}".strip() for ob in o["data"]["objs"]}


STATE_RU = {"built": "есть", "absent": "пусто", "hidden": "закрыт", "unsure": "не уверен", "outside": "вне зоны",
            "n/a": "не оценивается"}


def evidence_images(old, new, obj, items, runs, res=0.06):
    """BEFORE | AFTER top view (survey texture, first surface from above) around the elements that appeared,
    each outlined and numbered as in the report table. Returns the image path."""
    import warp as wp
    from PIL import Image, ImageDraw, ImageFont
    from scan4d import Scan, to_survey
    wp.init()
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    T, corr = runs[new]["T"], runs[new]["corr"].get(obj)
    boxes = []
    for k, e in enumerate(items, 1):
        p = to_survey(e["pts"], obj, T, corr)
        boxes.append((k, p[:, :2].min(0), p[:, :2].max(0)))
    lo = np.min([b[1] for b in boxes], 0) - 3
    hi = np.max([b[2] for b in boxes], 0) + 3
    W, H = int((hi[0] - lo[0]) / res), int((hi[1] - lo[1]) / res)
    scale = min(1.0, 1400 / max(W, H))
    X, Y = np.meshgrid(lo[0] + (np.arange(W) + .5) * res, hi[1] - (np.arange(H) + .5) * res)
    panels = []
    for d in (old, new):
        _, col = Scan(d).first_hit_z(np.column_stack([X.ravel(), Y.ravel()]), colours=True)
        im = Image.fromarray(col.reshape(H, W, 3)).resize((int(W * scale), int(H * scale)))
        dr = ImageDraw.Draw(im)
        for k, a, b in boxes:
            x0, y0 = (a[0] - lo[0]) / res * scale, (hi[1] - b[1]) / res * scale
            x1, y1 = (b[0] - lo[0]) / res * scale, (hi[1] - a[1]) / res * scale
            dr.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], outline=(255, 0, 255), width=2)
            dr.text((x1 + 3, y0 - 2), str(k), fill=(255, 0, 255), font=font)
        dr.rectangle([0, 0, 150, 22], fill=(0, 0, 0))
        dr.text((5, 3), f"{ddmm(d)} — {'до' if d == old else 'после'}", fill=(255, 255, 255), font=font)
        panels.append(im)
    out = Image.new("RGB", (panels[0].width * 2 + 10, panels[0].height), (255, 255, 255))
    out.paste(panels[0], (0, 0))
    out.paste(panels[1], (panels[0].width + 10, 0))
    dst = DIR / "evidence" / f"{old}_{new}"
    dst.mkdir(parents=True, exist_ok=True)
    path = dst / f"{obj}.jpg"
    out.save(path, quality=88)
    return path


def explain_geometric(old, new, els_survey):
    """Raw scan changes not explained by model elements: ground works (volumes) and the rest."""
    import footprints
    from scipy.spatial import cKDTree
    path = VIEW / f"changes_{old}_{new}.json"
    if not path.exists():
        return None
    pair = json.loads(path.read_text(encoding="utf-8"))
    tree = cKDTree(els_survey[:, :2]) if len(els_survey) else None
    ground, other, inside = [], [], 0
    for c in pair["changes"]:
        T = footprints._change_triangles(c, old, new)
        allT = np.concatenate([T["old"], T["new"]])
        if not len(allT):
            continue
        cen = allT.mean(1)
        near = tree.query(cen[:, :2], k=1, distance_upper_bound=1.0)[0] if tree is not None else np.full(len(cen), np.inf)
        if np.mean(np.isfinite(near)) >= 0.5:
            inside += 1                     # on a model element: already told element by element
            continue
        fp = footprints.footprint(c, old, new)
        if c["kind"] == "equipment":
            continue                        # machinery / vehicles / temporary material: not progress
        if fp and fp["ground"]:
            for p in fp["parts"]:
                ground.append(dict(zone=c["zoneName"], sign=p["sign"], area=p["area"], vol=p["vol"],
                                   at=[round(float(x), 1) for x in np.mean(c["bbox"], 0)[:2]]))
        else:
            other.append(dict(zone=c["zoneName"], kind=c["kind"], area=round(c["areaAdded"] + c["areaRemoved"], 1),
                              height=c["height"], at=[round(float(x), 1) for x in np.mean(c["bbox"], 0)[:2]]))
    return dict(ground=ground, other=other, on_model=inside, total=len(pair["changes"]))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    H = json.loads((DIR / "history.json").read_text(encoding="utf-8"))
    dates = H["dates"]
    old, new = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else (dates[-2], dates[-1])
    i_new = dates.index(new)
    runs = {d: json.loads((DIR / f"{d}.json").read_text(encoding="utf-8")) for d in (old, new)}
    hist = H["elements"]
    els, o = elements()
    meta = {e["id"]: e for e in els}
    names = obj_names(o)
    rows = {r["num"]: r for r in o["data"]["rows"]}

    # 1. appeared between old and new (first seen on a survey after old, up to new)
    # Three different things, told apart in the report:
    #   new  - the place was seen EMPTY on a survey since `old`, now built: it really appeared in this interval
    #   seen - built now, never seen before (was hidden / not judged): appeared on or before `new`
    #   inferred elements (proved by what stands on them) are not reported as appearances at all
    appeared = defaultdict(lambda: defaultdict(Counter))
    app_ids = defaultdict(list)
    for i, h in hist.items():
        fb = h["first_built"]
        if fb and old < fb <= new and not h.get("inferred"):
            e = meta[i]
            kind = "new" if h["last_absent"] and h["last_absent"] >= old else "seen"
            appeared[e["obj"]][e["key"]][kind] += 1
            app_ids[e["obj"]].append((i, kind))
    totals = defaultdict(lambda: defaultdict(Counter))
    for i, h in hist.items():
        e = meta[i]
        st = h["status"] if h["first_built"] is None or h["first_built"] <= new else "absent"
        totals[e["obj"]][e["key"]][st] += 1

    # 2. schedule rows: built share among the row's checkable elements
    by_row = defaultdict(Counter)
    for i, h in hist.items():
        e = meta[i]
        st = "built" if h["first_built"] and h["first_built"] <= new and h["status"] != "conflict" else \
             ("absent" if h["status"] in ("absent", "built") else "unknown")
        for r in e["rows"]:
            by_row[r][st] += 1
    progress = []
    for num, c in by_row.items():
        r = rows.get(num)
        if not r:
            continue
        n = sum(c.values())
        lo, hi = c["built"] / n, (c["built"] + c["unknown"]) / n
        progress.append(dict(num=num, name=r["name"], obj=r.get("secname", ""), n=n, built=c["built"], unknown=c["unknown"],
                             fact_lo=round(lo, 3), fact_hi=round(hi, 3), plan=round(plan_at(r, new), 3)))
    progress.sort(key=lambda p: [int(x) for x in p["num"].split(".")])

    # 3. model vs site
    shifts = {k: v for k, v in runs[new]["corr"].items() if np.hypot(v[0], v[1]) > 0.5 or abs(v[2]) > 0.3}
    extra = defaultdict(list)
    sib = defaultdict(Counter)
    for i, h in hist.items():
        sib[(meta[i]["obj"], meta[i]["key"])][h["status"]] += 1
    for i, h in hist.items():
        e = meta[i]
        s = sib[(e["obj"], e["key"])]
        if h["status"] == "absent" and h["obs"].count("A") >= 3 and s["built"] >= 0.8 * (s["built"] + s["absent"]) and s["built"] >= 10:
            extra[(e["obj"], e["key"])].append(e["n"])
    conflicts = Counter((meta[i]["obj"], meta[i]["key"]) for i, h in hist.items() if h["status"] == "conflict")

    # 4. raw scan changes outside the model
    from scan4d import prepare_elements, to_survey
    from model4d import axis_namer
    prepared = {e["id"]: e for e in prepare_elements()}
    T, corr = runs[new]["T"], runs[new]["corr"]
    pts = [to_survey(e["pts"], e["obj"], T, corr.get(e["obj"])) for e in prepared.values() if e.get("shape")]
    geo = explain_geometric(old, new, np.concatenate(pts))

    # Evidence: per building, a BEFORE | AFTER picture and the measurements of every element reported.
    axis = axis_namer(o)
    evidence = {}
    for obj, lst in app_ids.items():
        lst = sorted(lst, key=lambda x: (x[1] != "new", meta[x[0]]["key"], meta[x[0]]["n"]))[:40]
        items = [prepared[i] for i, _ in lst]
        img = evidence_images(old, new, obj, items, runs)
        rows_ = []
        for k, (i, kind) in enumerate(lst, 1):
            e = meta[i]
            rows_.append(dict(n=k, id=i, key=e["key"], name=NAMES.get(e["key"], e["key"]), where=axis(e), kind=kind,
                              obs=hist[i]["obs"], old=runs[old]["elements"].get(i, {}), new=runs[new]["elements"].get(i, {})))
        evidence[obj] = dict(image=str(img.relative_to(DIR)).replace("\\", "/"), rows=rows_)

    # 5. coverage on the new survey
    states = Counter(r["state"] for r in runs[new]["elements"].values())
    checkable = sum(v for k, v in states.items() if k not in ("n/a", "outside"))

    rep = dict(old=old, new=new, appeared={o_: {k: dict(c) for k, c in v.items()} for o_, v in appeared.items()},
               totals={o_: {k: dict(c) for k, c in v.items()} for o_, v in totals.items()}, progress=progress,
               shifts=shifts, notes=runs[new].get("notes", {}), extra={f"{a}|{b}": v for (a, b), v in extra.items()},
               conflicts={f"{a}|{b}": v for (a, b), v in conflicts.items()}, outside_model=geo,
               coverage=dict(states), evidence=evidence)
    (DIR / f"report_{old}_{new}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    md = render(rep, names, dates)
    (DIR / f"report_{old}_{new}.md").write_text(md, encoding="utf-8")
    print(md)


def measured(r):
    """One survey's evidence for an element, in words with its numbers."""
    st = r.get("state")
    if not st:
        return "—"
    if st in ("outside", "n/a"):
        return STATE_RU[st]
    s = f"**{STATE_RU[st]}**"
    if "support" in r:
        top = r.get("seen", 0), r.get("below", 0), r.get("above", 0)
        view = max(zip(top, ("на своей высоте", "ниже", "выше")))
        s += f": скан у {r['support']:.0%} точек; сверху {view[1]} ({view[0]:.0%})"
    if r.get("why"):
        s += f"; {r['why']}"
    return s


def render(rep, names, dates):
    old, new = rep["old"], rep["new"]
    L = [f"# Изменения на площадке {ddmm(old)} → {ddmm(new)}", ""]
    n_new = sum(c.get("new", 0) for v in rep["appeared"].values() for c in v.values())
    n_seen = sum(c.get("seen", 0) for v in rep["appeared"].values() for c in v.values())
    g = rep["outside_model"] or {}
    cut = sum(p["vol"] for p in g.get("ground", []) if p["sign"] == "cut")
    fill = sum(p["vol"] for p in g.get("ground", []) if p["sign"] == "fill")
    L.append(f"Появилось элементов модели: **{n_new}** (на {ddmm(old)} на их месте было видно пусто); ещё {n_seen} впервые видны "
             f"построенными. Земляные работы вне зданий: выемка {abs(cut):,.0f} м³, насыпь {fill:,.0f} м³. "
             f"Изменений вне модели на ручной просмотр: **{len(g.get('other', []))}**.".replace(",", " "))
    L += ["", "## Что появилось", "",
          "«Появилось» — на прошлой съёмке место было видно пустым. «Впервые видно» — раньше элемент не был виден "
          "(закрыт или без уверенного ответа), мог стоять и раньше. Балки, прогоны, связи и стойки фонаря "
          "фотограмметрия восстанавливает хуже колонн и плит — по ним нужна проверка по фото.", ""]
    if not rep["appeared"]:
        L.append("Новых элементов модели съёмка не показала.")
    for obj, keys in sorted(rep["appeared"].items()):
        tot = rep["totals"][obj]
        parts = []
        for k, c in sorted(keys.items(), key=lambda kv: -sum(kv[1].values())):
            t = tot[k]
            allk = sum(t.values())
            what = " + ".join(x for x in (f"появилось {c['new']}" if c.get("new") else "",
                                           f"впервые видно {c['seen']}" if c.get("seen") else "") if x)
            low = " ⚠ проверить по фото" if k in LOW_CONFIDENCE else ""
            parts.append(f"{NAMES.get(k, k)}: {what} (всего стоит {t.get('built', 0)} из {allk}){low}")
        L.append(f"- **{names.get(obj, obj)}**: " + "; ".join(parts))
    L += ["", "## Ход работ по графику на " + ddmm(new), "",
          "Факт — доля элементов строки, которые съёмка видит построенными; диапазон — когда часть элементов не видна (засыпаны, внутри здания).", "",
          "| № | Работа | Факт по съёмке | План на дату | Разница |", "| --- | --- | --- | --- | --- |"]
    for p in rep["progress"]:
        if p["n"] < 3:
            continue
        f = f"{p['fact_lo']:.0%}" if p["fact_hi"] - p["fact_lo"] < 0.05 else f"{p['fact_lo']:.0%}–{p['fact_hi']:.0%}"
        diff = ""
        if p["fact_hi"] < p["plan"] - 0.05:
            diff = f"отстаёт на {p['plan'] - p['fact_hi']:.0%}"
        elif p["fact_lo"] > p["plan"] + 0.05:
            diff = f"опережает на {p['fact_lo'] - p['plan']:.0%}"
        L.append(f"| {p['num']} | {p['name']} ({p['obj']}) | {f} | {p['plan']:.0%} | {diff} |")
    L += ["", "## Где модель расходится с площадкой", ""]
    any_ = False
    for obj, c in rep["shifts"].items():
        any_ = True
        L.append(f"- **{names.get(obj, obj)}** стоит не там, где в модели: сдвиг {np.hypot(c[0], c[1]):.1f} м в плане"
                 + (f", {c[2]:+.2f} м по высоте" if abs(c[2]) > 0.05 else "") + ".")
    for obj, note in rep["notes"].items():
        if "неоднозначно" in note and "прошлой" not in note:
            continue
        any_ = True
        L.append(f"- {names.get(obj, obj)}: {note}.")
    for k, v in rep["extra"].items():
        obj, key = k.split("|")
        any_ = True
        L.append(f"- **{names.get(obj, obj)}**: {len(v)} шт. «{NAMES.get(key, key)}» есть в модели, но на площадке на их местах пусто "
                 f"во всех съёмках, хотя остальные такие же построены — вероятно, лишние в модели.")
    for k, v in rep["conflicts"].items():
        obj, key = k.split("|")
        any_ = True
        L.append(f"- {names.get(obj, obj)}: «{NAMES.get(key, key)}» — {v} шт. с противоречивыми съёмками (были видны, потом пусто) — проверить по фото.")
    if not any_:
        L.append("Расхождений не найдено.")
    L += ["", "## Изменения вне модели", ""]
    if g:
        for p in sorted(g["ground"], key=lambda p: -abs(p["vol"]))[:12]:
            L.append(f"- {p['zone']}: {'насыпь' if p['sign'] == 'fill' else 'выемка'} {abs(p['vol']):.0f} м³ на {p['area']:.0f} м² (x={p['at'][0]}, y={p['at'][1]})")
        for p in sorted(g["other"], key=lambda p: -p["area"])[:15]:
            L.append(f"- {p['zone']}: неопознанное изменение {p['area']:.0f} м², высота {p['height']} м (x={p['at'][0]}, y={p['at'][1]}) — посмотреть")
        L.append(f"\nИз {g['total']} геометрических изменений {g['on_model']} пришлись на элементы модели и учтены выше.")
    else:
        L.append("Геометрическое сравнение этой пары съёмок не запускалось.")
    L += ["", "## Доказательства по каждому элементу", "",
          "Как читать измерения. «Скан у N% точек» — у какой доли точек поверхности элемента в съёмке есть "
          "отсканированная поверхность ближе 0,3 м (у балок 0,35 м). «Сверху» — что первым видно, если смотреть "
          "вертикально вниз на верх элемента: «на своей высоте» (верх элемента на месте), «ниже» (там пусто, видна "
          "земля или плита под ним), «выше» (элемент чем-то закрыт). «Есть» ставится, только если обе проверки "
          "согласны; «пусто» — только если пусто и на месте, и вокруг. История по съёмкам: "
          + " · ".join(ddmm(d) for d in dates) + " (Е — есть, П — пусто, З — закрыт, ? — не уверен).", ""]
    for obj, ev in rep["evidence"].items():
        L += [f"### {names.get(obj, obj)}", "", f"![{obj}]({ev['image']})", "",
              "| № | Элемент | Где | История | " + f"{ddmm(old)} | {ddmm(new)} |", "| --- | --- | --- | --- | --- | --- |"]
        for r in ev["rows"]:
            hist_s = r["obs"].replace("B", "Е").replace("A", "П").replace("H", "З").replace("-", "·").replace(".", "·")
            L.append(f"| {r['n']} | {r['name']}{' (появился)' if r['kind'] == 'new' else ''} | {r['where'] or '—'} | {hist_s} | "
                     f"{measured(r['old'])} | {measured(r['new'])} |")
        L.append("")
    cov = rep["coverage"]
    chk = sum(v for k, v in cov.items() if k not in ("n/a", "outside"))
    L += ["", "## Насколько съёмка позволяет судить", "",
          f"Из {chk} проверяемых элементов на {ddmm(new)}: видны построенными {cov.get('built', 0)}, видно пустое место {cov.get('absent', 0)}, "
          f"закрыты другими конструкциями или грунтом {cov.get('hidden', 0)}, без уверенного ответа {cov.get('unsure', 0)}. "
          f"Внутреннее оборудование и тонкие слои (мембраны, подготовка) по съёмке не оцениваются.",
          "", f"Учтены съёмки: {', '.join(ddmm(d) for d in dates)}."]
    return "\n".join(L)


if __name__ == "__main__":
    main()
