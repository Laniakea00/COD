"""Build the 4D page «BIM ЦОД Экибастуз 4D.html» from the base page and the measured data, in one step.

  base:   prototype/data/base_v35.html   (the platform page with the v34 row and v35 hall positions)
  steps:  build_v37.py (fact estimate, forecast)  ->  build_v39.py (fact mode = model as measured)
          ->  build_v40.py (plan/fact switch, site view, stair towers)
  temp:   prototype/work/page/
  output: COD/BIM ЦОД Экибастуз 4D.html

Usage: python build_page.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "data" / "base_v35.html"
TMP = ROOT / "work" / "page"
OUT = ROOT.parent / "BIM ЦОД Экибастуз 4D.html"


def run(script, src, dst):
    r = subprocess.run([sys.executable, str(HERE / script), str(src), str(dst)], cwd=HERE, capture_output=True,
                       text=True, encoding="utf-8")
    print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "", flush=True)
    if r.returncode:
        print(r.stderr)
        raise SystemExit(f"{script} failed")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    TMP.mkdir(parents=True, exist_ok=True)
    run("build_v37.py", BASE, TMP / "v37.html")
    run("build_v39.py", TMP / "v37.html", TMP / "v39.html")
    run("build_v40.py", TMP / "v39.html", OUT)
    print("page:", OUT)


if __name__ == "__main__":
    main()
