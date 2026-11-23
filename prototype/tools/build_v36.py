"""v36 of the 4D page: the fact on every survey date, measured by the 3D scan (facts4d.py / progress4d.py).

What changes against v35 (positions of v34/v35 are kept):
  DATA.factHist  per survey date, per building, per element key: one value per element of the model -
                 1 built, 0 seen empty, null not decided by the scan (closed, merged with neighbours, outside
                 the zones of interest, not measurable)
  DATA.cut/today the last survey; DATA.drone.date/src likewise; DATA.drone.manualDate keeps 11.11, the date of
                 the hand-made marks (fx) that stay as they were
  DATA.drone.obs status (k, days), forecast (fc) and note per building - from the scan; the hand-made fx stay
  DATA.rows fact max(proven by the scan, hand-made mark of 11.11) for rows the scan measures (10+ elements):
                 construction only adds, so a mark of 11.11 still holds on 16.11
Page code:
  the timeline snaps to every survey date (marks on the timeline); on a survey date the page shows the fact of
  that date: scan value per element; where the scan did not decide - the hand-made mark if the date is on or
  after 11.11, otherwise the plan of that date
Usage: python build_v36.py <v35.html> <v36.html>
"""
import datetime as dt
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from model4d import load_export

ROOT = Path(__file__).resolve().parent.parent
FACTS = ROOT / "work" / "facts"
PROGRESS = ROOT / "work" / "progress" / "progress.json"


# ---------------------------------------------------------------- embedded DATA (const DATA = {...} in the last script)
def _match_end(s, start):
    depth, instr, esc = 0, False, False
    for k in range(start, len(s)):
        ch = s[k]
        if instr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                instr = False
            continue
        if ch == '"':
            instr = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return k + 1
    raise ValueError("unterminated object")


def find_data(html):
    base = html.rfind("<script>") + 8
    m = re.compile(r"const\s+DATA\s*=\s*([\[{])").search(html, base)
    s = m.start(1)
    return s, _match_end(html, s)


def replace_once(h, old, new):
    n = h.count(old)
    if n != 1:
        raise SystemExit(f"expected exactly one occurrence, found {n}: {old[:80]!r}")
    return h.replace(old, new)


def ddmm(d):
    return dt.date.fromisoformat(d).strftime("%d.%m.%Y")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    src, out = sys.argv[1], sys.argv[2]
    h = Path(src).read_text(encoding="utf-8")
    s, e = find_data(h)
    D = json.loads(h[s:e])
    P = json.loads(PROGRESS.read_text(encoding="utf-8"))
    hist, changed, manual = scan_data(D, P)
    dates, last = P["surveys"], P["surveys"][-1]
    h = h[:s] + json.dumps(D, ensure_ascii=False, separators=(",", ":")) + h[e:]
    h = patch_code(h, dates, last)
    Path(out).write_text(h, encoding="utf-8", newline="")
    sizes = {d: sum(len(a) for ob in fx.values() for a in ob.values()) for d, fx in hist.items()}
    print(f"factHist: {sizes}")
    print(f"rows with the scan fact: {changed}; cut/today -> {last}; manual marks kept from {manual}")
    print("written", out)


def scan_data(D, P):
    """The scan's fact written into the page's DATA (steps 1-4 of the module docstring)."""
    dates = P["surveys"]
    last = dates[-1]

    # element counts per part (building, key) from the 4D export the scan works on
    o = load_export()
    N = {(p["obj"], p["key"]): len(p["items"]) for p in o["parts"] if p.get("items")}

    # 1. per survey: per building/key one value per element
    hist = {}
    for d in dates:
        f = json.loads((FACTS / f"{d}.json").read_text(encoding="utf-8"))
        arr = {}
        for r in f["elements"]:
            v = {"built": 1, "absent": 0}.get(r["state"])
            if v is None:
                continue
            k = (r["obj"], r["key"])
            a = arr.setdefault(k, [None] * N[k])
            a[r["index"]] = v
        fx = defaultdict(dict)
        for (obj, key), a in arr.items():
            fx[obj][key] = a
        hist[d] = fx
    D["factHist"] = dict(dates=dates, src="3D-модели съёмок с дрона против 4D-модели (скан, по элементам)", fx=hist)

    # 2. dates
    manual = D["drone"]["date"]
    D["drone"]["manualDate"] = manual
    D["cut"] = D["today"] = D["drone"]["date"] = last
    D["drone"]["src"] = (f"съёмки с дрона {ddmm(dates[0])}–{ddmm(last)}: 3D-модель каждой съёмки сверена с 4D-моделью "
                         f"по элементам; ручные отметки {ddmm(manual)} — там, где скан элемент не определил")

    # 3. rows: proven fact (or the hand-made mark of 11.11 if higher) for rows the scan measures
    prow = {R["num"]: R for R in P["rows"]}
    changed = 0
    for r in D["rows"]:
        R = prow.get(r["num"])
        if not R or R["n"] < P["min_rows_n"]:
            continue
        lo = R["series"][-1]["fact_lo"]
        if r.get("fact") is None or lo >= r["fact"]:
            r["fact"], r["fsrc"] = round(lo, 2), "scan"
            changed += 1

    # 4. per building: status, lag, forecast and note from the scan
    secs = {sec["id"]: sec["name"] for sec in D["secs"]}
    objs = {ob["id"]: ob for ob in D["objs"]}
    best = P["best_method"]
    for ob in D["drone"]["obs"]:
        sec = objs.get(ob["obj"], {}).get("sec")
        rs = [R for R in P["rows"] if R["sec"] == sec and R["n"] >= P["min_rows_n"]]
        if not rs:
            continue
        cur = [R["series"][-1] for R in rs]
        # lag in the best case (unknown counted as built): a lag shown is a lag for sure
        lags = [c["lag_hi"] for c, R in zip(cur, rs) if c["lag_hi"] is not None and c["plan"] > 0]
        days = max(0, max(lags)) if lags else 0
        ob["k"] = "ok" if days <= 2 else ("warn" if days <= 10 else "lag")
        ob["days"] = days
        built = sum(c["built"] for c in cur)
        unk = sum(c["unknown"] for c in cur)
        n = sum(c["n"] for c in cur)
        ob["note"] = (f"Скан {ddmm(last)}: подтверждено построенными {built} из {n} измеряемых элементов, "
                      f"не определено {unk}. Отставание по графику — до {days} дн (считая неопределённые построенными).")
        # forecast: the row in progress with the latest forecast finish
        live = [(R, R["forecast"][best]) for R in rs if 0 < R["series"][-1]["fact_lo"] < 1 and R["forecast"][best]["finish"]]
        if live:
            R, fc = max(live, key=lambda x: x[1]["finish"])
            ob["fc"] = (f"{R['name']}: по темпу последних съёмок окончание ≈ {ddmm(fc['finish'])} "
                        f"(по графику {ddmm(R['e'])}).")
    return hist, changed, manual


def patch_title(h, dates, last):
    return replace_once(h, "<title>QTwin · ЦОД Экибастуз · 4D · факт 11.11.2026 · график 13.10</title>",
                        f"<title>QTwin · ЦОД Экибастуз · 4D · факт по съёмкам {ddmm(dates[0])[:5]}–{ddmm(last)} · график 13.10</title>")


def patch_code(h, dates, last):
    """v36 page code: the fact of each survey date on the timeline."""
    h = patch_title(h, dates, last)
    h = replace_once(h, "cls:'по аналогии со снимком', cnt:'подсчёт по снимку'};",
                     "cls:'по аналогии со снимком', cnt:'подсчёт по снимку', scan:'3D-скан съёмки (доказано)'};")
    h = replace_once(h, "const factAt = r => r.factv;   // null → не замерено",
                     """const factAt = r => r.factv;   // null → не замерено
/* факт по каждой съёмке (скан): 1 — построено, 0 — место пустое, null — скан не определил */
const FH = DATA.factHist || null;
const MANUAL = P(DATA.drone.manualDate || DATA.cut);
const factKey = () => S.factKey || DATA.today;
function factFx(p){
  const man = (p.o.drone && p.o.drone.fx) ? p.o.drone.fx[p.key] : null;
  const d = P(factKey());
  const byObj = FH && FH.fx[factKey()] ? FH.fx[factKey()][p.o.id] : null;
  const h = byObj ? byObj[p.key] : null;
  if (!h) return d >= MANUAL ? man : null;
  let planN = null;
  return h.map((v, i) => {
    if (v != null) return v;
    if (d >= MANUAL && man != null) return Array.isArray(man) ? (man[i] ?? 0) : man;
    if (planN == null) planN = p.frac(d, false)[0] * h.length;
    return i < planN ? 1 : 0;
  });
}""")
    h = replace_once(h, "    const fx = (fact && this.o.drone && this.o.drone.fx) ? this.o.drone.fx[this.key] : null;",
                     "    const fx = fact ? factFx(this) : null;\n"
                     "    if (fact && fx == null && P(factKey()) < MANUAL) return this.frac(t, false);")
    h = replace_once(h, "rng.addEventListener('input', () => { const t = T0 + rng.value * DAY; if (Math.abs(t - TODAY) <= DAY) { if (!S.fact) setFact(true); return; } setDate(t); });",
                     "rng.addEventListener('input', () => { const t = T0 + rng.value * DAY; "
                     "const fd = FH ? FH.dates.find(k => Math.abs(t - P(k)) <= DAY) : (Math.abs(t - TODAY) <= DAY ? DATA.today : null); "
                     "if (fd) { if (!S.fact || factKey() !== fd) setFact(true, fd); return; } setDate(t); });")
    h = replace_once(h, "function setFact(on){ S.fact = on; $('factbtn').setAttribute('aria-pressed', on); if (on) { S.t = TODAY; rng.value = Math.round((TODAY - T0) / DAY); if (S.play) setPlay(false); }",
                     "function setFact(on, key){ S.fact = on; $('factbtn').setAttribute('aria-pressed', on); if (on) { S.factKey = key || DATA.today; S.t = P(S.factKey); rng.value = Math.round((S.t - T0) / DAY); if (S.play) setPlay(false); PARTS.forEach(p => { p.fs = p.fg = -1; }); }")
    h = replace_once(h, "$('hint').textContent = on ? `Факт · съёмка ${fmt(CUT)} · янтарный контур — по плану должно быть`",
                     "$('hint').textContent = on ? `Факт · съёмка ${fmt(P(factKey()))} · янтарный контур — по плану должно быть`")
    h = replace_once(h, "$('marks').querySelector('.now').onclick = () => setFact(true);",
                     "$('marks').querySelector('.now').onclick = () => setFact(true);\n"
                     "  if (FH) { FH.dates.filter(k => k !== DATA.today).forEach(k => { const m = document.createElement('div'); "
                     "m.className = 'mk cut'; m.style.left = tx(P(k)) + '%'; m.title = 'Факт · съёмка ' + fmt(P(k)); "
                     "m.onclick = () => setFact(true, k); $('marks').appendChild(m); }); }")
    return h


if __name__ == "__main__":
    main()
