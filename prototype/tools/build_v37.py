"""v37 of the 4D page: two modes on one timeline.

  План            - the schedule as it is (the page's original behaviour).
  Факт и прогноз  - up to the last survey: the fact; after it: the forecast. On every survey date the outline
                    (ghost) is what the forecast made at the previous survey expected for that date, and the hint
                    gives the forecast's error there - so each new survey shows how wrong the forecast was.

Fact of a schedule row on a date (rows the scan measures, 10+ elements):
  lo, hi  - proven built share, and that plus the elements the scan could not decide (progress4d.py)
  est     - lo + w * (hi - lo): w is calibrated on the hand-made marks of 11.11 (w = where the hand-made share
            lies between lo and hi that day); rows without a mark take the mean w of the rows with one.
            Made non-decreasing over the surveys (construction only adds). Between surveys: linear.
            Before the first survey: the first survey's value scaled back along the plan curve.
  Rows the scan does not measure: the hand-made mark of 11.11 (scaled back along the plan before 11.11);
            rows with no mark: the plan shifted by the building's lag.
Forecast after the last survey (made from the surveys up to it - the same code makes the "previous" forecast
for the error check):
  pace    - the row's own pace over its last 3 surveys, a straight line (best on this site: progress4d.py
            backtest, 7 pp mean error vs 27 pp of the plan)
  rows not started yet / without a pace - the plan shifted by how late the row is at that survey
Per element: the elements the scan proved built are always shown; the rest of the row's share is filled in the
model's order (the order the plan fills them).

Usage: python build_v37.py <v35.html> <v37.html>
"""
import datetime as dt
import json
import statistics
import sys
from pathlib import Path

from build_v36 import PROGRESS, ddmm, find_data, patch_title, replace_once, scan_data
from facts4d import plan_at

JS = r"""
/* ---------------- факт и прогноз (v37) ---------------- */
const FX2 = DATA.fx2;
const SD = FX2.dates.map(P), NS = SD.length, LASTT = SD[NS - 1], MANUAL = P(FX2.manualDate);
const surveyIdx = t => { let j = -1; for (let i = 0; i < NS; i++) if (SD[i] <= t + DAY / 2) j = i; return j; };
const snapKey = t => { const j = SD.findIndex(s => Math.abs(s - t) <= DAY / 2); return j >= 0 ? FX2.dates[j] : null; };
function lagDays(r, share, at){                 // how many days after the plan reached `share` the row is at `at`
  if (share >= 1) share = 0.999;
  if (share <= 0) return Math.max(0, (at - r.t0) / DAY);
  let lo = r.t0, hi = r.t1;
  for (let k = 0; k < 40; k++){ const m = (lo + hi) / 2; if (planAt(r, m) >= share) hi = m; else lo = m; }
  return (at - hi) / DAY;
}
/* остаток работы строки от момента `at`: не раньше её начала по графику, сдвинутого на отставание здания,
   и со скоростью стройки K (доля плановой скорости, измерена по идущим работам: на этом объекте ≈ 0,5) */
const K = FX2.K || 1;
/* скорость стройки K измерена на строительных работах; инженерия, оборудование, отделка и ПНР идут по срокам ГПР
   и в дату окончания строительства не входят (пользователь, 20.11) */
const BUILD_STG = new Set(['prep', 'pit', 'found', 'frame', 'roof', 'wall']);
/* внутренние работы (перегородки, внутренние помещения) не учитываются, хоть и стоят под этапом «стены» (пользователь, 20.11) */
const isBuild = r => BUILD_STG.has(r.stg) && !/внутрен/i.test(r.name);
/* очерёдность: работа здания не начинается раньше, чем закончится его предыдущий этап (фундамент → каркас →
   стены/кровля → …); разрыв между ними по графику растягивается на скорость стройки */
const STGI = {}; DATA.stages.forEach((s, i) => STGI[s[0]] = i);
const PRED = {};
ROWS.forEach(r => { let best = null;
  ROWS.forEach(q => { if (q === r || q.sec !== r.sec || !(q.t0 < r.t0) || (STGI[q.stg] ?? 0) >= (STGI[r.stg] ?? 0)) return;
    if (!best || q.t1 > best.t1) best = q; });
  PRED[r.num] = best; });
const FIN = {};
function finishOf(r, upto){
  const key = r.num + '|' + upto; if (key in FIN) return FIN[key];
  FIN[key] = SD[upto] + 160 * 7 * DAY;                        // защита от зацикливания
  let t = SD[upto], f = null;
  if (rowFact(r, t, upto) >= 0.999) f = t;
  for (let k = 0; f == null && k < 160; k++){ t += 7 * DAY; if (rowFact(r, t, upto) >= 0.999) f = t; }
  return FIN[key] = f ?? t;
}
const REACH = {};
function reachOf(p, share, upto){                 // когда по прогнозу предыдущий этап дойдёт до доли share
  const key = p.num + '|' + upto + '|' + share.toFixed(3); if (key in REACH) return REACH[key];
  REACH[key] = SD[upto] + 160 * 7 * DAY;
  let t = SD[upto];
  for (let k = 0; k < 160 && rowFact(p, t, upto) < share; k++) t += 7 * DAY;
  return REACH[key] = t;
}
function laterPlan(r, t, base, at, upto){
  if (base >= 0.999) return 1;
  let start = Math.max(at, r.t0 + (FX2.secLag[r.sec] || 0) * DAY);
  const p = PRED[r.num], u = upto ?? NS - 1;
  if (p && base < 0.02) {
    const sh = planAt(p, r.t0);                   // по графику эта работа начинается, когда предыдущая готова на sh
    start = Math.max(start, sh >= 0.999 ? finishOf(p, u) + (r.t0 - p.t1) / K : reachOf(p, sh, u));
  }
  const dur = Math.max(DAY, (r.t1 - r.t0) * (1 - base) / (isBuild(r) ? K : 1));
  const x = clamp((t - start) / dur, 0, 1);
  return base + (1 - base) * x * x * (3 - 2 * x);
}
/* доля строки ГПР по факту/прогнозу на дату t, если известны съёмки 0..upto */
function rowFact(r, t, upto){
  upto = upto ?? NS - 1;
  const tu = SD[upto];
  const e = FX2.rows[r.num];
  if (e){
    if (t <= SD[0]) { const p0 = planAt(r, SD[0]); return p0 > 0 ? Math.min(e[0], e[0] * planAt(r, t) / p0) : (t >= SD[0] ? e[0] : 0); }
    if (t <= tu) { let i = 0; while (i < upto && SD[i + 1] < t) i++; const a = SD[i], b = SD[Math.min(i + 1, upto)];
      return b > a ? e[i] + (e[Math.min(i + 1, upto)] - e[i]) * (t - a) / (b - a) : e[i]; }
    const last = e[upto];
    if (last >= 0.999) return 1;
    const k0 = Math.max(0, upto - 2);
    let slope = 0;
    if (upto > k0) { const xs = [], ys = []; for (let k = k0; k <= upto; k++){ xs.push((SD[k] - SD[k0]) / DAY); ys.push(e[k]); }
      const mx = xs.reduce((a, v) => a + v, 0) / xs.length, my = ys.reduce((a, v) => a + v, 0) / ys.length;
      let num = 0, den = 0; xs.forEach((x, k) => { num += (x - mx) * (ys[k] - my); den += (x - mx) ** 2; }); slope = den > 0 ? Math.max(0, num / den) : 0; }
    if (slope <= 1e-6) return Math.max(last, laterPlan(r, t, last, tu, upto));   // не начато / встало: остаток со скоростью стройки
    // Идущая работа не медленнее скорости стройки: доказанная доля растёт медленно, когда остаток — то, что скан
    // плохо видит (фермы, стойки фонаря: каркас ЭЦ 6.3 при 68 % уходил по своему «темпу» до 2028 г.).
    return Math.max(Math.min(1, last + slope * (t - tu) / DAY), laterPlan(r, t, last, tu, upto));
  }
  const m = r.fact0;                                  // ручная отметка 11.11 (или вывод из неё)
  if (m != null){
    if (t < MANUAL) { const pm = planAt(r, MANUAL); return pm > 0 ? Math.min(m, m * planAt(r, t) / pm) : 0; }
    if (t <= Math.max(tu, MANUAL)) return m;
    return m >= 0.999 ? 1 : laterPlan(r, t, m, Math.max(tu, MANUAL), upto);
  }
  const lag = FX2.secLag[r.sec] || 0;
  if (t <= tu) return clamp(planAt(r, t - lag * DAY), 0, 1);
  return laterPlan(r, t, clamp(planAt(r, tu - lag * DAY), 0, 1), tu, upto);
}
/* прогноз готовности: когда по этому прогнозу закончится последняя работа ГПР */
const T1_PLAN = T1;
const COMPLETE = Math.max(...ROWS.filter(isBuild).map(r => finishOf(r, NS - 1)));
/* для проверки: что страница рисует по элементу здания (в консоли: qtwinPart('1-EC01-02', 'slabs')) */
window.qtwinPart = (id, key) => PARTS.filter(p => p.o.id === id && p.key === key).map(p => ({N: p.N, size: p.size,
  items: p.items.map(i => [+i.x.toFixed(2), +i.y.toFixed(2), +i.z.toFixed(2), i.sx, i.sy, i.sz, i.grow, i.dir]),
  bbox: (p.geom.computeBoundingBox(), [p.geom.boundingBox.min.toArray(), p.geom.boundingBox.max.toArray()]),
  frac: p.frac(S.t, S.fact), hidden: p.hidden, visible: p.solid.visible}));
/* для проверки: прогнозное окончание каждой строки ГПР (в консоли браузера: qtwinForecast()) */
window.qtwinForecast = () => ROWS.map(r => ({num: r.num, name: r.name, stg: r.stg, sec: r.sec, plan_start: fmt(r.t0), plan_end: fmt(r.t1), forecast_end: fmt(finishOf(r, NS - 1)),
  now: +rowFact(r, LASTT).toFixed(3),
  measured: !!FX2.rows[r.num], pred: PRED[r.num] ? PRED[r.num].num : null})).sort((a, b) => P(b.forecast_end.split('.').reverse().join('-')) - P(a.forecast_end.split('.').reverse().join('-')));
T1 = Math.max(T1, COMPLETE + 21 * DAY);
/* ошибка прогноза: что обещал прогноз со съёмки j-1 на съёмку j, против факта j (п.п., по строкам, которые идут) */
function forecastError(j){
  if (j < 1) return null;
  let s = 0, b = 0, n = 0;
  ROWS.forEach(r => { const e = FX2.rows[r.num]; if (!e) return;
    if (e[j - 1] >= 0.999 || (e[j] <= 0.001 && e[j - 1] <= 0.001)) return;
    const d = rowFact(r, SD[j], j - 1) - e[j]; s += Math.abs(d); b += d; n++; });
  return n ? {mae: 100 * s / n, bias: 100 * b / n, n} : null;
}
const FERR = []; for (let j = 1; j < NS; j++) FERR.push(forecastError(j));
const FERR_MEAN = (() => { const v = FERR.slice(2).filter(Boolean); return v.length ? v.reduce((a, x) => a + x.mae, 0) / v.length : null; })();
/* по элементам: доказанное сканом показано всегда, остальное — по доле строки в порядке модели */
function partFact(p, t, upto){
  if (!p.rows.length) { const man = p.o.drone && p.o.drone.fx ? p.o.drone.fx[p.key] : null;
    const v = Array.isArray(man) ? man.reduce((a, x) => a + Math.abs(x), 0) / Math.max(1, man.length) : (man ?? 0);
    return {share: t >= MANUAL ? v : 0, arr: null}; }
  let ps = 0; p.rows.forEach(r => ps += rowFact(r, t, upto)); ps /= p.rows.length;
  let share = clamp((ps - p.a) / (p.b - p.a), 0, 1); if (p.inv) share = 1 - share;
  const j = Math.min(surveyIdx(t), upto ?? NS - 1);
  const h = j >= 0 && FX2.el[FX2.dates[j]] && FX2.el[FX2.dates[j]][p.o.id] ? FX2.el[FX2.dates[j]][p.o.id][p.key] : null;
  if (!h || h.length !== p.N || p.inv) return {share, arr: null};
  const arr = h.map(v => v === 1 ? 1 : 0);
  let cnt = arr.reduce((a, v) => a + v, 0);
  const need = Math.round(share * p.N), after = t > SD[j] + DAY / 2;
  for (const pass of [0, 1]) for (let i = 0; i < p.N && cnt < need; i++){
    if (arr[i]) continue;
    if (pass === 0 && h[i] !== null) continue;          // сначала то, что скан не определил
    if (pass === 1 && !(after && h[i] === 0)) continue; // пустые места — только после этой съёмки
    arr[i] = 1; cnt++; }
  return {share: cnt / p.N, arr};
}
"""


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    src, out = sys.argv[1], sys.argv[2]
    h = Path(src).read_text(encoding="utf-8")
    s, e = find_data(h)
    D = json.loads(h[s:e])
    P = json.loads(PROGRESS.read_text(encoding="utf-8"))
    manual_rows = {r["num"]: r.get("fact") for r in D["rows"]}          # hand-made marks, before the scan
    manual_date = D["drone"]["date"]
    hist, changed, _ = scan_data(D, P)
    dates, last = P["surveys"], P["surveys"][-1]
    mi = dates.index(manual_date) if manual_date in dates else None

    # per measured row: est series, w calibrated on the hand-made marks
    rows = [R for R in P["rows"] if R["n"] >= P["min_rows_n"]]
    ws = {}
    for R in rows:
        m = manual_rows.get(R["num"])
        if m is None or mi is None:
            continue
        lo, hi = R["series"][mi]["fact_lo"], R["series"][mi]["fact_hi"]
        if hi - lo > 0.02:
            ws[R["num"]] = min(1.0, max(0.0, (m - lo) / (hi - lo)))
    w_def = statistics.mean(ws.values()) if ws else 0.5
    est = {}
    for R in rows:
        # Rows without a hand-made mark: only what the scan proved (w = 0). Counting part of the undecided
        # elements there gave works that have not started a false start (1-AF02 frame grew far too fast).
        w = ws.get(R["num"], 0.0)
        v, run = [], 0.0
        for x in R["series"]:
            run = max(run, x["fact_lo"] + w * (x["fact_hi"] - x["fact_lo"]))
            v.append(round(run, 4))
        est[R["num"]] = v
    # Speed of the site against the schedule: actual pace / planned pace over the last 3 survey intervals, for the
    # rows in progress. Works not started yet are forecast at this speed, not at the schedule's.
    ks = []
    rows_by = {r["num"]: r for r in D["rows"]}
    t0, t1 = dates[-4], dates[-1]
    days = (dt.date.fromisoformat(t1) - dt.date.fromisoformat(t0)).days
    for R in rows:
        v = est[R["num"]]
        if not 0.05 < v[-1] < 0.95:
            continue
        r = rows_by[R["num"]]
        planned = (plan_at(r, t1) - plan_at(r, t0)) / days
        if planned > 0.002:
            ks.append((v[-1] - v[-4]) / days / planned)
    k_site = min(1.0, max(0.25, statistics.median(ks))) if ks else 1.0
    # building lag for rows without a fact: median best-case lag of its measured rows at the last survey
    sec_lag = {}
    for sec in {R["sec"] for R in rows}:
        lags = [R["series"][-1]["lag_hi"] for R in rows if R["sec"] == sec and R["series"][-1]["plan"] > 0
                and R["series"][-1]["lag_hi"] is not None]
        sec_lag[sec] = max(0, statistics.median(lags)) if lags else 0
    D["fx2"] = dict(dates=dates, manualDate=manual_date, wDefault=round(w_def, 3), w=ws, rows=est, secLag=sec_lag,
                    K=round(k_site, 3), Kn=len(ks), el=D["factHist"]["fx"])
    del D["factHist"]
    for r in D["rows"]:
        r["fact0"] = manual_rows.get(r["num"])
    h = h[:s] + json.dumps(D, ensure_ascii=False, separators=(",", ":")) + h[e:]

    # ---------------------------------------------------------------- page code
    h = patch_title(h, dates, last)
    # the timeline runs to the forecast completion (T1 is moved there once the forecast is known)
    h = replace_once(h, "const T0 = P(DATA.d0), T1 = P(DATA.mile.d), CUT = P(DATA.cut), TODAY = P(DATA.today);",
                     "const T0 = P(DATA.d0); let T1 = P(DATA.mile.d); const CUT = P(DATA.cut), TODAY = P(DATA.today);")
    h = replace_once(h, "for (let y = 2026; y <= 2027; y++)", "for (let y = 2026; y <= new Date(T1).getUTCFullYear(); y++)")
    h = replace_once(h, "$('ticks').innerHTML = tk.filter((_, i) => i % 3 === 0 || i === tk.length - 1)",
                     "$('ticks').innerHTML = tk.filter((_, i) => i % (tk.length > 20 ? 6 : 3) === 0 || i === tk.length - 1)")
    h = replace_once(h, "<div class=\"mk mile\" style=\"left:${tx(T1)}%\" title=\"веха ${fmt(T1)}\"></div>",
                     "<div class=\"mk mile\" style=\"left:${tx(T1_PLAN)}%\" title=\"веха по графику ${fmt(T1_PLAN)}\"></div>"
                     "<div class=\"mk cut now\" style=\"left:${tx(COMPLETE)}%\" title=\"Прогноз окончания строительства (без инженерных работ) по фактической скорости стройки — ${fmt(COMPLETE)}\">"
                     "<b>стройка ≈ ${fmt(COMPLETE)}</b></div>")
    h = replace_once(h, "cls:'по аналогии со снимком', cnt:'подсчёт по снимку'};",
                     "cls:'по аналогии со снимком', cnt:'подсчёт по снимку', scan:'3D-скан съёмки (доказано)'};")
    # fact0: the hand-made mark with the page's own inference ("следует из более поздних отметок")
    h = replace_once(h, "const factAt = r => r.factv;   // null → не замерено",
                     "ROWS.concat(SUMS).forEach(r => { if (r.fact0 === undefined) r.fact0 = null; });\n"
                     "ROWS.forEach(r => { if (r.fact0 == null && r.fsrc2 === 'следует из более поздних отметок') r.fact0 = 1; });\n"
                     "const factAt = r => (typeof S !== 'undefined' && S.fact) ? rowFact(r, S.t) : r.factv;   // null → не замерено\n"
                     + JS)
    # part shares in the fact mode
    h = replace_once(h, "  frac(t, fact){\n    if (this.always) return [1,1];",
                     "  frac(t, fact){\n    if (this.always) return [1,1];\n"
                     "    if (fact) { const cur = partFact(this, t);\n"
                     "      const j = S.factKey ? FX2.dates.indexOf(S.factKey) : -1;\n"
                     "      let g = cur.share;\n"
                     "      if (j >= 1) g = Math.max(cur.share, partFact(this, t, j - 1).share);      // контур — прогноз с прошлой съёмки\n"
                     "      else if (S.planGhost) g = Math.max(cur.share, this.frac(t, false)[1]);\n"
                     "      return cur.arr ? [cur.share, g, cur.arr] : [cur.share, g]; }")
    # timeline: the fact mode stays while scrubbing; survey dates snap
    h = replace_once(h, "if (!keepFact && S.fact) setFact(false);",
                     "if (keepFact === false && S.fact) setFact(false);\n  if (S.fact) { S.factKey = snapKey(S.t); factHint(); }")
    h = replace_once(h, "rng.addEventListener('input', () => { const t = T0 + rng.value * DAY; if (Math.abs(t - TODAY) <= DAY) { if (!S.fact) setFact(true); return; } setDate(t); });",
                     "rng.addEventListener('input', () => { let t = T0 + rng.value * DAY; "
                     "if (S.fact) { const k = FX2.dates.find(d => Math.abs(t - P(d)) <= DAY); if (k) t = P(k); setDate(t, true); return; } "
                     "setDate(t); });")
    h = replace_once(h, "function setFact(on){ S.fact = on; $('factbtn').setAttribute('aria-pressed', on); if (on) { S.t = TODAY; rng.value = Math.round((TODAY - T0) / DAY); if (S.play) setPlay(false); }",
                     "function setFact(on, key){ S.fact = on; $('factbtn').setAttribute('aria-pressed', on); "
                     "if (on) { if (key) S.t = P(key); S.factKey = snapKey(S.t); rng.value = Math.round((S.t - T0) / DAY); } "
                     "PARTS.forEach(p => { p.fs = p.fg = -1; });")
    h = replace_once(h, "$('hint').textContent = on ? `Факт · съёмка ${fmt(CUT)} · янтарный контур — по плану должно быть` : 'ЛКМ — орбита · колесо — зум · ПКМ — панорама · клик по элементу — характеристики'; }",
                     "if (on) factHint(); else $('hint').textContent = 'План по ГПР · ЛКМ — орбита · колесо — зум · ПКМ — панорама · клик по элементу — характеристики'; }\n"
                     "function factHint(){\n"
                     "  const pp = v => (v >= 0 ? '' : '−') + Math.abs(v).toFixed(1).replace('.', ',') + ' п.п.';\n"
                     "  let s;\n"
                     "  if (S.factKey) { const j = FX2.dates.indexOf(S.factKey); const er = FERR[j - 1];\n"
                     "    s = `Факт · съёмка ${fmt(SD[j])}` + (er ? ` · контур — прогноз со съёмки ${fmt(SD[j - 1])}, ошибка ${er.mae.toFixed(1).replace('.', ',')} п.п. (смещение ${er.bias >= 0 ? '+' : ''}${pp(er.bias)})` : ' · первая съёмка, прогноза до неё нет'); }\n"
                     "  else if (S.t > LASTT) s = `Прогноз от съёмки ${fmt(LASTT)} по темпу последних съёмок` + (FERR_MEAN != null ? ` · средняя ошибка такого прогноза на прошлых съёмках ${FERR_MEAN.toFixed(1).replace('.', ',')} п.п.` : '');\n"
                     "  else if (S.t < SD[0]) s = `До первой съёмки (${fmt(SD[0])}) — оценка назад по графику`;\n"
                     "  else { const j = surveyIdx(S.t); s = `Факт между съёмками ${fmt(SD[j])} и ${fmt(SD[j + 1])} — по прямой между ними`; }\n"
                     "  $('hint').textContent = s;\n"
                     "}")
    h = replace_once(h, "$('hint').textContent = HINT[site];",
                     "$('hint').textContent = HINT[site]; if (S.fact && site === 'kt') factHint();")
    h = replace_once(h, "function setPlay(on){ S.play = on; if (on && S.fact) setFact(false);",
                     "function setPlay(on){ S.play = on;")
    h = replace_once(h, "id=\"factbtn\" aria-pressed=\"false\" title=\"Текущий статус работ — съёмка 11.11.2026\"><i></i>Факт · 11.11</button>",
                     f"id=\"factbtn\" aria-pressed=\"false\" title=\"Переключить: план по ГПР / факт по съёмкам и прогноз после {ddmm(last)}\"><i></i>Факт и прогноз</button>")
    h = replace_once(h, "$('marks').querySelector('.now').onclick = () => setFact(true);",
                     "$('marks').querySelector('.now').onclick = () => setFact(true, FX2.dates[NS - 1]);\n"
                     "  FX2.dates.slice(0, -1).forEach(k => { const m = document.createElement('div'); "
                     "m.className = 'mk cut'; m.style.left = tx(P(k)) + '%'; m.title = 'Факт · съёмка ' + fmt(P(k)); "
                     "m.onclick = () => setFact(true, k); $('marks').appendChild(m); });")
    Path(out).write_text(h, encoding="utf-8", newline="")
    print(f"w (calibration on the hand-made marks of {manual_date}): {len(ws)} rows, mean {w_def:.2f}")
    print("building lag (days) for rows without a fact:", sec_lag)
    print(f"site speed K = {k_site:.2f} of the schedule's (median of {len(ks)} rows in progress)")
    print(f"rows with an estimate: {len(est)}; written {out}")


if __name__ == "__main__":
    main()
