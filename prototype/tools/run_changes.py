"""One command for a new survey: what changed on site, in words, without image or language models.

    python run_changes.py 2026-11-16            (the survey must already be in work/site/<date>)

Steps (each skipped if its result is already there; --force redoes them):
  1. scan4d.py    every element of the 4D model against the new survey (built / absent / hidden / unsure)
  2. history4d.py one appearance date per element over ALL surveys (construction only adds)
  3. detect.py + export.py   raw geometric changes against the previous survey (for what the model lacks)
  4. changes4d.py report: what appeared, progress vs schedule, model vs site, changes outside the model
  5. describe_changes.py words for every raw change from the 4D model (replaces the old AI labels of label.py)
  6. build_html.py  the "what changed" page: COD/COD changes.html
Result: work/scan4d/report_<previous>_<date>.md and .json, COD/COD changes.html
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
SITE = ROOT / "work" / "site"


def step(title, args):
    print(f"\n=== {title}", flush=True)
    r = subprocess.run([sys.executable, *args], cwd=TOOLS)
    if r.returncode:
        sys.exit(f"step failed: {title}")


def main():
    date = sys.argv[1]
    force = "--force" in sys.argv
    if not (SITE / date / "meta.json").exists():
        sys.exit(f"no survey {SITE / date}: convert and cut it first (obj_dump.py / dump.mjs, then prepare.py)")
    dates = sorted(p.name for p in SITE.iterdir() if (p / "meta.json").exists())
    prev = [d for d in dates if d < date]
    out = ROOT / "work" / "scan4d"
    todo = [d for d in dates if d <= date and (force and d == date or not (out / f"{d}.json").exists())]
    if todo:
        step(f"4D model vs surveys {', '.join(todo)}", ["scan4d.py", *todo])
    step("history of every element", ["history4d.py"])
    if prev:
        old = prev[-1]
        pair = f"{old}_{date}"
        if force or not (ROOT / "viewer" / "data" / f"changes_{pair}.json").exists():
            step(f"geometric changes {old} -> {date}", ["detect.py", f"site/{old}", f"site/{date}"])
            step("export changes", ["export.py", f"site/{old}", f"site/{date}"])
        step("report", ["changes4d.py", old, date])
        step("descriptions from the model", ["describe_changes.py", old, date])
        step("page 'COD changes.html'", ["build_html.py", str(ROOT.parent / "COD changes.html")])
        print(f"\nReport: {out / f'report_{pair}.md'}")


if __name__ == "__main__":
    main()
