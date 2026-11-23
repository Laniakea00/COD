"""v39 of the 4D page: two modes, both on the 3D model.

  План            - the model by the schedule (the page's original behaviour).
  Факт и прогноз  - the model as it is built: every element is shown or not by what the algorithm determined
                    for the survey on or before the date (no filling by the plan, no estimated shares):
                      1. the scan saw it built on that survey or earlier (or something built stands on it)
                         -> shown;
                      2. the scan saw its place empty on that survey or later -> not shown;
                      3. the scan saw it covered from above on that survey or earlier (backfilled footing)
                         -> shown;
                      4. otherwise (not decided by the scan, or not measurable: rebar, thin layers, earthworks,
                         equipment) -> the hand-made mark of 11.11 (DATA.drone.obs fx) if the date is on or after
                         11.11, or if the element's schedule rows had to be finished by the date; else not shown;
                      5. elements nothing ever measured (outside the zones of interest or not checkable, and
                         without a hand-made mark) have no fact at all: they follow the plan of the date, so that
                         the site around does not look dug up.
                    After the last survey: the model of the last survey plus, per part, as many further elements
                    (in the model's order) as the forecast adds: pace of the schedule row over its last 3 surveys
                    (v37 rowFact). On a survey date the hint gives how far the previous survey's forecast was off.
Built on top of v37 (python build_v37.py ...): it carries the forecast code (rowFact, FERR) and the switching.

Usage: python build_v39.py <v37.html> <v39.html>
"""
import datetime as dt
import json
import re
import sys
from pathlib import Path

from build_v36 import find_data, replace_once
from model4d import EARTH_KEYS, load_export
from scan4d import ROOT

FACTS = ROOT / "work" / "facts"
SCAN = ROOT / "work" / "scan4d"


def manual_items(fx, n):
    """Hand-made mark of a part as one value per element (a number means: that share, filled in order)."""
    if fx is None:
        return None
    if isinstance(fx, list):
        return [float(v) for v in fx] if len(fx) == n else None
    k = round(abs(fx) * n)
    return [1.0] * k + [0.0] * (n - k)


def build_states(D):
    hist = json.loads((SCAN / "history.json").read_text(encoding="utf-8"))
    dates = hist["dates"]
    H = hist["elements"]
    manual_date = D["drone"].get("manualDate") or D["drone"]["date"]
    rows_end = {r["num"]: r["e"] for r in D["rows"]}
    man = {ob["obj"]: ob.get("fx", {}) for ob in D["drone"]["obs"]}
    o = load_export()
    parts = [(pi, p) for pi, p in enumerate(o["parts"]) if p.get("items")]
    scan_state, fill, in_zone = {}, {}, {}
    for d in dates:
        f = json.loads((SCAN / f"{d}.json").read_text(encoding="utf-8"))["elements"]
        scan_state[d] = {i: r["state"] for i, r in f.items()}
        fill[d] = {i: (r["fill"], r.get("side_u", "low"), r.get("side_v", "low")) for i, r in f.items() if r["state"] == "partial"}
        in_zone[d] = {r["id"] for r in json.loads((FACTS / f"{d}.json").read_text(encoding="utf-8"))["elements"]}
    out, stats = {}, {}
    covered = set()                                    # construction only adds: covered once -> built from then on
    part_fill = {}                                     # partly laid decks: largest share seen so far
    for d in dates:
        covered |= {i for i, st in scan_state[d].items() if st == "hidden"}
        for i, (v, su, sv) in fill[d].items():
            part_fill[i] = (max(part_fill.get(i, (0.0,))[0], v), su, sv)
        for i, st in scan_state[d].items():
            if st == "built":
                part_fill.pop(i, None)                 # seen whole: no longer partial
        el, c = {}, {"scan_built": 0, "scan_empty": 0, "covered": 0, "manual": 0, "none": 0, "no_data_plan": 0}
        for pi, p in parts:
            n = len(p["items"])
            mi = manual_items(man.get(p["obj"], {}).get(p["key"]), n)
            ends = [rows_end[r] for r in p.get("rows", []) if r in rows_end]
            due = bool(ends) and max(ends) <= d
            arr = []
            for k in range(n):
                i = f"{pi}:{k}"
                h = H.get(i)
                if i in part_fill and h and h["first_built"] and h["first_built"] <= d:
                    # the page grows a partial item from one end: k > 0 keeps the lower x (u) end for grow "x",
                    # the lower three.js z (= higher v) end for grow "z"; a negative k keeps the other end
                    v, su, sv = part_fill[i]
                    it = p["items"][k]
                    grow, gdir = (it[9] if len(it) > 9 else "y"), (it[10] if len(it) > 10 else 1) or 1
                    sign = (1 if su == "low" else -1) if grow == "x" else ((1 if sv == "high" else -1) if grow == "z" else 1)
                    arr.append(round(v * sign * gdir, 3)); c["partial"] = c.get("partial", 0) + 1
                elif h and h["first_built"] and h["first_built"] <= d:
                    arr.append(1); c["scan_built"] += 1
                elif h and h["last_absent"] and h["last_absent"] >= d:
                    arr.append(0); c["scan_empty"] += 1
                elif i in covered:
                    arr.append(1); c["covered"] += 1
                elif mi is not None and (d >= manual_date or due) and mi[k] != 0:
                    arr.append(round(mi[k], 3)); c["manual"] += 1
                elif h is None and mi is None and (i not in in_zone[d] or p["key"] in EARTH_KEYS):
                    # outside the zones of interest, or ground works: no fact at all -> the plan (so the site
                    # around does not look dug up). Inside the zones a not-measured element (e.g. the facade of
                    # 1-AD01) is not taken from the plan: it stays off.
                    arr.append(None); c["no_data_plan"] += 1
                else:
                    arr.append(0); c["none"] += 1
            el.setdefault(p["obj"], {})[p["key"]] = arr
        out[d] = el
        stats[d] = c
    # sand backfill of the halls (sand4d.py): not a model element, one item per 4 x 4 m cell
    sand_file = SCAN / "sand.json"
    if sand_file.exists():
        sand = json.loads(sand_file.read_text(encoding="utf-8"))
        for d in dates:
            for obj, filled in sand["filled"].get(d, {}).items():
                out[d].setdefault(obj, {})["sandfx"] = filled
        D["sand"] = dict(cell=sand["cell"], halls=sand["halls"])
    return dict(dates=dates, manualDate=manual_date, el=out), stats


JS = r"""
/* ---------------- факт как есть: модель по результатам сверки со сканом (v39) ---------------- */
const FX3 = DATA.fx3;
function partShare(p, t){
  if (!p.rows.length) return 0;
  let ps = 0; p.rows.forEach(r => ps += rowFact(r, t)); ps /= p.rows.length;
  return clamp((ps - p.a) / (p.b - p.a), 0, 1);
}
"""

FRAC = """  frac(t, fact){
    if (fact && S.site === 'kt') {                    // факт как есть; после последней съёмки — прогноз
      const g0 = S.planGhost ? this.frac(t, false)[1] : 0;
      const j = surveyIdx(Math.min(t, LASTT));
      if (j < 0) return [0, g0];
      const byObj = FX3.el[FX3.dates[j]][this.o.id];
      const base = byObj ? byObj[this.key] : null;
      if (!base || base.length !== this.N) return this.frac(t, false);   // не элемент стройки (подписи и т. п.)
      const arr = base.slice();
      if (arr.includes(null)) { const np = Math.round(this.frac(t, false)[0] * this.N);   // нет данных — по плану
        for (let i = 0; i < arr.length; i++) if (arr[i] === null) arr[i] = i < np ? 1 : 0; }
      if (t > LASTT + DAY / 2 && !this.inv) {
        let add = Math.round(Math.max(0, partShare(this, t) - partShare(this, LASTT)) * this.N);
        for (let i = 0; i < arr.length && add > 0; i++) if (Math.abs(arr[i]) < 1) { arr[i] = 1; add--; }
      }
      const s = arr.reduce((a, v) => a + Math.abs(v), 0) / Math.max(1, arr.length);
      return [s, Math.max(s, g0), arr];
    }
    if (this.always) return [1,1];"""

HINT = r"""function factHint(){
  const f1 = v => v.toFixed(1).replace('.', ',');
  const j = surveyIdx(Math.min(S.t, LASTT));
  let s;
  if (j < 0) s = `Факт · до первой съёмки (${fmt(SD[0])}) факта нет`;
  else if (S.t <= LASTT + DAY / 2) {
    const er = S.factKey ? FERR[j - 1] : null;
    s = `Факт · модель по сверке со съёмкой ${fmt(SD[j])}` + (S.factKey ? '' : ' (последняя до этой даты)')
      + (er ? ` · прогноз со съёмки ${fmt(SD[j - 1])} ошибся на ${f1(er.mae)} п.п.` : '');
  } else s = `Прогноз · факт ${fmt(LASTT)} + что достроят к ${fmt(S.t)} (идущие работы — по их темпу, остальные — со скоростью стройки ${f1(100 * K)} % от графика)`
      + (FERR_MEAN != null ? ` · ошибка прогноза ≈ ${f1(FERR_MEAN)} п.п.` : '');
  $('hint').textContent = s + ` · окончание строительства ≈ ${fmt(COMPLETE)} (без инженерных работ; по графику ${fmt(T1_PLAN)})`;
}"""


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    src, out = sys.argv[1], sys.argv[2]
    h = Path(src).read_text(encoding="utf-8")
    s, e = find_data(h)
    D = json.loads(h[s:e])
    D["fx3"], stats = build_states(D)
    h = h[:s] + json.dumps(D, ensure_ascii=False, separators=(",", ":")) + h[e:]
    h = replace_once(h, "/* по элементам: доказанное сканом показано всегда", JS + "/* по элементам: доказанное сканом показано всегда")
    # sand backfill parts of the halls (not in the 4D model): one 4 x 4 m cell per item, from -2.28 to -0.20 m
    h = replace_once(h, "/* ---------------- обновление сцены ---------------- */",
                     "/* обратная засыпка песком корпусов (по скану, sand4d.py; в 4D-модели её нет) */\n"
                     "if (DATA.sand) Object.entries(DATA.sand.halls).forEach(([id, s]) => {\n"
                     "  const o = OBJS.find(x => x.id === id); if (!o) return;\n"
                     "  const c = DATA.sand.cell, hh = s.z_top - s.z_bot;\n"
                     "  new Part(o, {key:'sandfx', stage:'pit', layer:'pads', pos:'.6', site:'kt', geom: boxG(c, hh, c), size:{x:c, z:c},\n"
                     "    items: s.cells.map(([u0, v0, u1, v1]) => it(X((u0 + u1) / 2), s.z_bot, Z((v0 + v1) / 2), {sx:(u1 - u0) / c, sz:(v1 - v0) / c, grow:'y'})),\n"
                     "    color:0xcaa46a, mc:0xcaa46a, rough:1, noShadow:true, step:'Обратная засыпка песком (по скану)'});\n"
                     "});\n"
                     "/* ---------------- обновление сцены ---------------- */")
    m = re.search(r"  frac\(t, fact\)\{\n    if \(this\.always\) return \[1,1\];\n    if \(fact\) \{.*?return cur\.arr \? \[cur\.share, g, cur\.arr\] : \[cur\.share, g\]; \}", h, re.S)
    if not m:
        raise SystemExit("v37 frac block not found")
    h = h[:m.start()] + FRAC + h[m.end():]
    m = re.search(r"function factHint\(\)\{\n.*?\n  \$\('hint'\)\.textContent = s;\n\}", h, re.S)
    if not m:
        raise SystemExit("factHint not found")
    h = h[:m.start()] + HINT + h[m.end():]
    # Partly done items (decks, walls) are shortened along their grow axis by the page's setMat, which needs the
    # part's length in `size`; most parts have none -> NaN -> the item vanished (1-EC01-02 deck, 1-AD01 walls).
    # The length is taken from the geometry when `size` does not give it.
    h = replace_once(h, "const len = this.size[g] * (g === 'x' ? sx : sz);",
                     "if (!this.geom.boundingBox) this.geom.computeBoundingBox(); const _bb = this.geom.boundingBox;\n"
                     "        const len = ((this.size && this.size[g]) || (g === 'x' ? _bb.max.x - _bb.min.x : _bb.max.z - _bb.min.z)) * (g === 'x' ? sx : sz);")
    # on the fact timeline the state steps at survey dates (no interpolation between them)
    h = replace_once(h, "title=\"Переключить: план по ГПР / факт по съёмкам и прогноз после",
                     "title=\"Переключить: модель по плану ГПР / модель по факту съёмок и прогноз после")
    Path(out).write_text(h, encoding="utf-8", newline="")
    for d, c in stats.items():
        print(d, c)
    print("written", out)


if __name__ == "__main__":
    main()
