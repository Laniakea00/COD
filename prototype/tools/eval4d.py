"""Accuracy of scan4d against the manual drone fact of the platform (drone.obs[].fx of the 4D export).

The manual fact gives, per building and element key, 1 (built), 0 (not built) or a list per item. Only
decisive answers of scan4d (built / absent) are scored; hidden / unsure are counted as abstentions.
Partial manual values (e.g. purlins "-0.45" = 45 % from one end) are skipped: no per-item truth.

Usage: python eval4d.py <date> [--list]        (truth: survey date of the manual fact, 2026-11-11)
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from model4d import EXPORT, elements
from scan4d import prepare_elements

ROOT = Path(__file__).resolve().parent.parent


def truth_of(fx, key, n):
    v = fx.get(key)
    if v is None:
        return None
    if isinstance(v, list):
        v = v[n] if n < len(v) else None
    if v in (0, 1):
        return int(v)
    return None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    date = sys.argv[1]
    res = json.loads((ROOT / "work" / "scan4d" / f"{date}.json").read_text(encoding="utf-8"))["elements"]
    if "--history" in sys.argv:
        # Judge the history (all surveys together) as of `date` instead of the single survey.
        H = json.loads((ROOT / "work" / "scan4d" / "history.json").read_text(encoding="utf-8"))["elements"]
        res = {}
        for i, h in H.items():
            if h["status"] == "conflict":
                st = "unsure"
            elif h["first_built"] and h["first_built"] <= date:
                st = "built"
            elif h["last_absent"] and h["last_absent"] >= date:
                st = "absent"          # seen empty on or after this date, before it ever appeared
            else:
                st = "unsure"
            res[i] = dict(state=st, obs=h["obs"])
    o = json.loads(Path(EXPORT).read_text(encoding="utf-8"))
    fx = {ob["obj"]: ob["fx"] for ob in o["data"]["drone"]["obs"] if ob.get("fx")}
    els = prepare_elements()
    conf = defaultdict(Counter)
    wrong = []
    for e in els:
        if e["obj"] not in fx or not e.get("shape"):
            continue
        t = truth_of(fx[e["obj"]], e["key"], e["n"])
        if t is None:
            continue
        if e["id"] not in res or res[e["id"]]["state"] == "outside":
            continue                    # outside the zones of interest: not compared, not scored
        st = res[e["id"]]["state"]
        fam = e["shape"]
        conf[fam][(t, st)] += 1
        if (st == "built" and t == 0) or (st == "absent" and t == 1):
            wrong.append((e, t, res[e["id"]]))
    tot = Counter()
    print(f"{'shape':7} {'truth=1':>28} {'truth=0':>28}   precision  coverage")
    for fam, c in conf.items():
        tot.update(c)
        dec = c[(1, "built")] + c[(0, "absent")] + c[(1, "absent")] + c[(0, "built")]
        allv = sum(c.values())
        ok = c[(1, "built")] + c[(0, "absent")]
        print(f"{fam:7} built {c[(1,'built')]:4} absent {c[(1,'absent')]:3} other {sum(v for (t,s),v in c.items() if t==1 and s not in ('built','absent')):4}"
              f"   built {c[(0,'built')]:3} absent {c[(0,'absent')]:4} other {sum(v for (t,s),v in c.items() if t==0 and s not in ('built','absent')):4}"
              f"   {ok / max(dec, 1):8.1%}  {dec / max(allv, 1):7.1%}")
    dec = tot[(1, "built")] + tot[(0, "absent")] + tot[(1, "absent")] + tot[(0, "built")]
    print(f"ALL: decisive {dec} of {sum(tot.values())}, correct {tot[(1,'built')] + tot[(0,'absent')]}, "
          f"wrong {tot[(1,'absent')] + tot[(0,'built')]}  -> precision {(tot[(1,'built')] + tot[(0,'absent')]) / max(dec,1):.2%}")
    by = Counter((e["obj"], e["key"], t, r["state"]) for e, t, r in wrong)
    print("\nDisagreements (obj, key, manual, scan4d): count")
    for k, v in by.most_common(40):
        print("  ", k, v)
    if "--list" in sys.argv:
        for e, t, r in wrong[:60]:
            print(e["obj"], e["key"], e["n"], "manual", t, r)


if __name__ == "__main__":
    main()
