"""Fact vs plan over all surveys, per schedule row (ГПР), with a forecast checked against the surveys that followed.

Fact of a row on a survey date: its elements in the zones of interest that the scan can judge (facts4d.py):
  fact_lo = built / n                      (proven built)
  fact_hi = (built + unknown) / n          (if every element the scan could not decide is built)
Plan: the schedule's share on that date (the platform's rule: smoothstep over [start, end]).
Lag: how many days ago the plan reached the fact share (negative = ahead of plan).

Forecast of a row's share on a future date, three ways:
  plan     - the schedule as it is
  pace     - the row's own pace over its last PACE_N surveys, continued in a straight line
  shifted  - the schedule curve moved by the row's current lag (same shape, started late)
Backtest: for every survey from the 4th on, each method forecasts it from the earlier surveys only; the error
against the measured fact (fact_lo) is averaged over the rows that were in progress. The method with the
smallest error is the one used for the forecast beyond the last survey - and the comparison is redone after
every new survey, so the choice follows what actually worked on this site.

Usage: python progress4d.py        -> work/progress/progress.json
"""
import datetime as dt
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from facts4d import plan_at
from model4d import load_export

ROOT = Path(__file__).resolve().parent.parent
FACTS = ROOT / "work" / "facts"
SCAN = ROOT / "work" / "scan4d"
OUT = ROOT / "work" / "progress"
PACE_N = 3          # surveys used for a row's pace
MIN_N = 10          # rows with fewer measured elements are shown but not used to judge the forecast methods
MEASURED = ("built", "absent", "unknown", "conflict")


def day(d):
    return dt.date.fromisoformat(d)


def lag_days(row, date, share):
    """Days between the survey date and the date when the plan reached `share` (negative: ahead)."""
    if share is None:
        return None
    t0, t1 = day(row["s"]), day(row["e"])
    if share <= 0:
        return (day(date) - t0).days if day(date) > t0 else 0
    # plan_at is monotone: walk the days of the row
    for k in range((t1 - t0).days + 1):
        t = t0 + dt.timedelta(days=k)
        if plan_at(row, t.isoformat()) >= share - 1e-9:
            return (day(date) - t).days
    return (day(date) - t1).days


def forecast(method, row, hist, target):
    """Share of a row on `target` from its history [(date, fact_lo), ...] (oldest first)."""
    if method == "plan":
        return plan_at(row, target)
    last_d, last_f = hist[-1]
    if method == "shifted":
        lag = lag_days(row, last_d, last_f)
        t = day(target) - dt.timedelta(days=lag)
        return plan_at(row, t.isoformat())
    if method == "pace":
        h = hist[-PACE_N:]
        if len(h) < 2:
            return last_f
        x = np.array([(day(d) - day(h[0][0])).days for d, _ in h], float)
        y = np.array([f for _, f in h])
        slope = np.polyfit(x, y, 1)[0] if x[-1] > x[0] else 0.0
        slope = max(slope, 0.0)                       # construction does not go backwards
        return float(min(1.0, last_f + slope * (day(target) - day(last_d)).days))
    raise ValueError(method)


def finish_date(method, row, hist, horizon="2028-12-31"):
    """First date the method's forecast reaches 100 % (None: not within the horizon / no pace)."""
    last_d, last_f = hist[-1]
    if last_f >= 1.0:
        return last_d
    t = day(last_d)
    while t <= day(horizon):
        t += dt.timedelta(days=1)
        if forecast(method, row, hist, t.isoformat()) >= 0.999:
            return t.isoformat()
    return None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    dates = json.loads((SCAN / "history.json").read_text(encoding="utf-8"))["dates"]
    o = load_export()
    rows = {r["num"]: r for r in o["data"]["rows"]}
    secs = {s["id"]: s["name"] for s in o["data"]["secs"]}

    # counts per row and survey
    per = defaultdict(dict)                     # num -> date -> Counter(state)
    per_bld = defaultdict(lambda: defaultdict(Counter))
    for d in dates:
        f = json.loads((FACTS / f"{d}.json").read_text(encoding="utf-8"))
        for e in f["elements"]:
            if e["state"] not in MEASURED:
                continue
            for n in e["rows"]:
                per[n].setdefault(d, Counter())[e["state"]] += 1

    out_rows = []
    for num, r in rows.items():
        series = []
        for d in dates:
            c = per.get(num, {}).get(d)
            n = sum(c.values()) if c else 0
            lo = c["built"] / n if n else None
            hi = (c["built"] + c["unknown"]) / n if n else None
            series.append(dict(date=d, n=n, built=c["built"] if c else 0, unknown=c["unknown"] if c else 0,
                               absent=c["absent"] if c else 0, conflict=c["conflict"] if c else 0,
                               fact_lo=None if lo is None else round(lo, 4), fact_hi=None if hi is None else round(hi, 4),
                               plan=round(plan_at(r, d), 4),
                               lag_lo=lag_days(r, d, lo), lag_hi=lag_days(r, d, hi)))
        n = max(s["n"] for s in series)
        out_rows.append(dict(num=num, name=r["name"], sec=r["sec"], secname=r.get("secname") or secs.get(r["sec"], ""),
                             s=r["s"], e=r["e"], stage=r.get("stg"), measured=n > 0, n=n,
                             platform_fact=r.get("fact"), platform_fact_src=r.get("fsrc"), series=series))

    # backtest of the forecast methods
    methods = ("plan", "pace", "shifted")
    bt = []
    for R in out_rows:
        if R["n"] < MIN_N:
            continue
        hist_all = [(s["date"], s["fact_lo"]) for s in R["series"]]
        row = rows[R["num"]]
        for j in range(3, len(dates)):
            hist = hist_all[:j]
            actual = hist_all[j][1]
            # only rows in progress around that time: not finished before, started by then
            if hist[-1][1] >= 0.999 or (actual <= 0.001 and hist[-1][1] <= 0.001):
                continue
            for m in methods:
                p = forecast(m, row, hist, dates[j])
                bt.append(dict(num=R["num"], target=dates[j], made_at=hist[-1][0], method=m,
                               forecast=round(p, 4), actual=actual, error=round(p - actual, 4)))
    score = {}
    for m in methods:
        e = np.array([b["error"] for b in bt if b["method"] == m])
        score[m] = dict(n=int(len(e)), mae=round(float(np.abs(e).mean()), 4) if len(e) else None,
                        bias=round(float(e.mean()), 4) if len(e) else None)
    best = min((m for m in methods if score[m]["mae"] is not None), key=lambda m: score[m]["mae"])

    # forecast beyond the last survey with every method (the best one is the headline)
    last = dates[-1]
    for R in out_rows:
        if not R["measured"]:
            continue
        row = rows[R["num"]]
        hist = [(s["date"], s["fact_lo"]) for s in R["series"]]
        R["forecast"] = {m: dict(finish=finish_date(m, row, hist),
                                 next_week=round(forecast(m, row, hist, (day(last) + dt.timedelta(days=7)).isoformat()), 4))
                         for m in methods}

    # buildings: sums over their measured rows
    bld = []
    for sec_id, name in secs.items():
        rs = [R for R in out_rows if R["sec"] == sec_id and R["measured"]]
        if not rs:
            continue
        ser = []
        for k, d in enumerate(dates):
            n = sum(R["series"][k]["n"] for R in rs)
            b = sum(R["series"][k]["built"] for R in rs)
            u = sum(R["series"][k]["unknown"] for R in rs)
            plan = sum(R["series"][k]["plan"] * R["series"][k]["n"] for R in rs) / n if n else None
            ser.append(dict(date=d, n=n, fact_lo=round(b / n, 4) if n else None,
                            fact_hi=round((b + u) / n, 4) if n else None, plan=None if plan is None else round(plan, 4)))
        bld.append(dict(sec=sec_id, name=name, rows=[R["num"] for R in rs], series=ser))

    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(generated=dt.datetime.now().isoformat(timespec="seconds"), surveys=dates, last_survey=last,
               methods=score, best_method=best, pace_surveys=PACE_N, min_rows_n=MIN_N,
               buildings=bld, rows=out_rows, backtest=bt)
    (OUT / "progress.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    print("surveys:", dates)
    print("forecast backtest (error of the share, 0..1):")
    for m, s in score.items():
        print(f"  {m:8s} n={s['n']:3d}  mean abs error {s['mae']}  bias {s['bias']:+}")
    print("best:", best)
    print(f"\n{'row':7s} {'n':>5s}  {'fact 16.11':>12s} {'plan':>6s} {'lag days':>10s}  {'платформа 11.11':>15s}  name")
    for R in out_rows:
        if not R["measured"]:
            continue
        s = R["series"][-1]
        print(f"{R['num']:7s} {R['n']:5d}  {s['fact_lo']:.0%}–{s['fact_hi']:.0%}".ljust(27)
              + f"{s['plan']:6.0%} {str(s['lag_lo']):>5s}/{str(s['lag_hi']):<5s}  "
              + f"{'' if R['platform_fact'] is None else format(R['platform_fact'], '.0%'):>15s}  {R['secname']} · {R['name']}")
    print("\nwritten", OUT / "progress.json")
    write_dash(res)


def write_dash(res):
    """Tables for the report page (work/progress/dash/*.json, {rows, meta}); meta carries this script's code so
    that every number on the page can be traced to how it was worked out."""
    D = OUT / "dash"
    D.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).read_text(encoding="utf-8")
    last, best = res["last_survey"], res["best_method"]
    base_meta = [dict(label="progress4d.py", value=code, type="code", lang="python"),
                 dict(label="Input", value="work/facts/<date>.json (facts4d.py: 3D scan vs 4D model, per element), "
                                           "data/cod4d_v33.json (schedule rows)"),
                 dict(label="Surveys", value=", ".join(res["surveys"])),
                 dict(label="Generated", value=res["generated"])]

    def pct(x):
        return None if x is None else round(100 * x, 1)

    rows_now, row_series = [], []
    for R in res["rows"]:
        if not R["measured"]:
            continue
        s = R["series"][-1]
        fc = R["forecast"][best]
        finish, note = fc["finish"], None
        # Nothing of the row was seen empty, the rest is only hidden (backfilled footings, covered parts): the
        # proven share cannot grow any more, so a pace forecast from it would be meaningless.
        if s["fact_lo"] >= 0.999:
            finish, note = None, "выполнено"
        elif s["fact_hi"] >= 0.999 and s["absent"] == 0:
            finish, note = None, "остаток закрыт, скан не видит"
        elif not finish:
            note = "темпа нет"
        delay = (day(finish) - day(R["e"])).days if finish else None
        rows_now.append(dict(row=R["num"], building=R["secname"], work=R["name"], elements=R["n"],
                             fact_min=pct(s["fact_lo"]), fact_max=pct(s["fact_hi"]), plan=pct(s["plan"]),
                             lag_min=s["lag_hi"], lag_max=s["lag_lo"],
                             platform_1111=pct(R["platform_fact"]) if R["platform_fact"] is not None else None,
                             plan_start=R["s"], plan_finish=R["e"], forecast_finish=finish, forecast_note=note,
                             forecast_delay=delay,
                             forecast_next_week=pct(fc["next_week"]), small=R["n"] < MIN_N))
        for x in R["series"]:
            row_series.append(dict(row=R["num"], date=x["date"], fact_min=pct(x["fact_lo"]), fact_max=pct(x["fact_hi"]),
                                   plan=pct(x["plan"]), built=x["built"], unknown=x["unknown"], elements=x["n"]))
    bld_series = []
    for B in res["buildings"]:
        for x in B["series"]:
            bld_series.append(dict(building=B["name"], date=x["date"], elements=x["n"],
                                   built=round(x["fact_lo"] * x["n"]) if x["n"] else 0,
                                   unknown=round((x["fact_hi"] - x["fact_lo"]) * x["n"]) if x["n"] else 0,
                                   fact_min=pct(x["fact_lo"]), fact_max=pct(x["fact_hi"]), plan=pct(x["plan"])))
    names = {"plan": "по плану (ГПР как есть)", "pace": "по темпу последних съёмок", "shifted": "план со сдвигом на текущее отставание"}
    backtest = []
    for m, s in res["methods"].items():
        backtest.append(dict(method=m, method_name=names[m], target="все", forecasts=s["n"],
                             error_pp=pct(s["mae"]), bias_pp=pct(s["bias"]), chosen=m == best))
    for t in sorted({b["target"] for b in res["backtest"]}):
        for m in res["methods"]:
            e = [b["error"] for b in res["backtest"] if b["target"] == t and b["method"] == m]
            backtest.append(dict(method=m, method_name=names[m], target=t, forecasts=len(e),
                                 error_pp=pct(float(np.abs(e).mean())), bias_pp=pct(float(np.mean(e))), chosen=m == best))
    unmeasured = [dict(row=R["num"], building=R["secname"], work=R["name"], plan_start=R["s"], plan_finish=R["e"],
                       plan=pct(R["series"][-1]["plan"]),
                       platform_1111=pct(R["platform_fact"]) if R["platform_fact"] is not None else None)
                  for R in res["rows"] if not R["measured"]]
    tables = dict(rows_now=rows_now, row_series=row_series, bld_series=bld_series, backtest=backtest, unmeasured=unmeasured)
    for name, rows in tables.items():
        (D / f"{name}.json").write_text(json.dumps(dict(rows=rows, meta=base_meta), ensure_ascii=False), encoding="utf-8")
    print("dashboard tables:", {k: len(v) for k, v in tables.items()}, "->", D)


if __name__ == "__main__":
    main()
