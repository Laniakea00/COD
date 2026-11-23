"""Element history over all surveys: when did each element appear?

Construction only adds: an element appears once and stays (it may later be covered - backfill over a
footing, a roof over a deck - which is "hidden", not "absent"). So for every element we choose ONE appearance
date that agrees best with all surveys at once: "built" before it and "absent" after it are the contradictions
it must avoid. One noisy survey cannot then flip an element back and forth; a real contradiction (seen built
twice, then clearly absent twice) is not hidden but reported for a manual look.

Per element the result is:
  first_built  - first survey where it is seen (appeared after `last_absent`, on or before this date)
  last_absent  - last survey before that where the place was seen empty (None = not seen empty)
  status       - built / absent / unknown / conflict, as of the latest survey
  support      - how many surveys agree with the chosen history, against - how many contradict it

Usage: python history4d.py            -> work/scan4d/history.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "work" / "scan4d"
W_BUILT, W_ABSENT = 1.0, 1.0


def load_runs():
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(DIR.glob("20*.json"))]
    return [r["date"] for r in runs], runs


def infer(obs):
    """obs: list of states per survey (oldest first). Returns the history dict."""
    n = len(obs)
    best = None
    for k in range(n + 1):                       # appears at survey k (k == n: not yet)
        against = sum(W_BUILT for t in range(k) if obs[t] == "built") + \
                  sum(W_ABSENT for t in range(k, n) if obs[t] == "absent")
        agree = sum(1 for t in range(k) if obs[t] == "absent") + sum(1 for t in range(k, n) if obs[t] in ("built", "hidden"))
        # Prefer fewer contradictions, then more agreement, then the LATEST appearance consistent with the
        # data (do not claim an element earlier than it was seen).
        key = (against, -agree, -k)
        if best is None or key < best[0]:
            best = (key, k, against, agree)
    _, k, against, agree = best
    seen_built = [t for t in range(n) if obs[t] == "built"]
    seen_absent = [t for t in range(n) if obs[t] == "absent"]
    if not seen_built and not seen_absent:
        status = "unknown"
    elif k == n:
        status = "absent" if seen_absent and seen_absent[-1] == max(t for t in range(n) if obs[t] in ("built", "absent")) else "unknown"
    else:
        status = "built"
    if against >= 2:
        status = "conflict"
    first_built = k if k < n and any(obs[t] == "built" for t in range(k, n)) else None
    if status == "built" and first_built is None:
        status = "unknown"
    last_absent = max((t for t in seen_absent if first_built is None or t < first_built), default=None)
    return dict(k=k, first_built=first_built, last_absent=last_absent, status=status,
                support=agree, against=against)


SUPPORT_GAP = 0.3   # m: B rests on A when B's bottom is within this of A's top and B stands over A in plan


def infer_supports(hist, dates):
    """What carries a built element must be built too: a standing column proves its pedestal and footing,
    a poured floor proves the walls and beams under it. Footings buried before the first survey are never
    seen, but this way they are known. Only "unknown" elements are filled in (status "built", source
    "inferred"); an element seen empty is never overruled - that contradiction is reported instead."""
    import numpy as np
    from model4d import elements
    els = {e["id"]: e for e in elements()[0]}
    by_obj = {}
    for i in hist:
        by_obj.setdefault(els[i]["obj"], []).append(i)
    changed = True
    while changed:
        changed = False
        for obj, ids in by_obj.items():
            built = [i for i in ids if hist[i]["status"] == "built" and hist[i]["first_built"]]
            for i in ids:
                h = hist[i]
                if h["status"] not in ("unknown",):
                    continue
                a = els[i]
                for j in built:
                    b = els[j]
                    if j == i or b["lo"][2] < a["hi"][2] - SUPPORT_GAP or b["lo"][2] > a["hi"][2] + SUPPORT_GAP:
                        continue
                    # B's plan centre over A's plan box (shrunk a little so a neighbour's edge does not count)
                    c = (b["lo"][:2] + b["hi"][:2]) / 2
                    if np.all(c > a["lo"][:2] + 0.05) and np.all(c < a["hi"][:2] - 0.05):
                        h["status"] = "built"
                        h["first_built"] = hist[j]["first_built"]
                        h["inferred"] = f"на нём стоит {b['key']}"
                        changed = True
                        built.append(i)
                        break


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    dates, runs = load_runs()
    ids = runs[-1]["elements"].keys()
    hist = {}
    from collections import Counter
    for i in ids:
        raw = [r["elements"].get(i, {}).get("state", "n/a") for r in runs]
        if all(o in ("n/a", "outside") for o in raw):
            continue
        obs = ["built" if o == "partial" else o for o in raw]       # partly laid deck: it exists (its share is kept)
        h = infer(obs)
        h["obs"] = "".join({"built": "B", "partial": "P", "absent": "A", "hidden": "H", "unsure": "?", "outside": "-", "n/a": "."}[o] for o in raw)
        h["first_built"] = dates[h["first_built"]] if h["first_built"] is not None else None
        h["last_absent"] = dates[h["last_absent"]] if h["last_absent"] is not None else None
        hist[i] = h
    infer_supports(hist, dates)
    out = dict(dates=dates, elements=hist)
    (DIR / "history.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("surveys:", dates)
    print("status:", Counter(h["status"] for h in hist.values()))
    print("conflicts (first 15):")
    for i, h in [(i, h) for i, h in hist.items() if h["status"] == "conflict"][:15]:
        print("  ", i, h["obs"])
    return out


if __name__ == "__main__":
    main()
