"""Auto-labels (photo_labels.py) for every survey with photos on the Kingston drive (D:).
Photos of another date are left out ("Замена из 07.11" in the 11.11 folder, night photos).
Usage: python run_photo_labels.py [date ...] [--every N]"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE.parent / "work" / "photos"
RUNS = {
    "2026-11-01": [r"D:\2026-11-01\Снимки 50м 3D", r"D:\2026-11-01\Снимки 100м"],
    "2026-11-04": [r"D:\2026-11-04\Снимки 50м 3D", r"D:\2026-11-04\Снимки 100м"],
    "2026-11-07": [r"D:\2026-11-07\Снимки 60м", r"D:\2026-11-07\Снимки 100м"],
    "2026-11-11": [r"D:\2026-11-11\План 2 (14-30)", r"D:\2026-11-11\План 3 (15-36)"],
    "2026-11-16": [r"D:\2026-11-16\Снимки 50м", r"D:\2026-11-16\Снимки 100м"],
}

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    every = "2"
    if "--every" in args:
        k = args.index("--every")
        every = args[k + 1]
        args = args[:k] + args[k + 2:]
    LOGS.mkdir(parents=True, exist_ok=True)
    for date in args or RUNS:
        for f in RUNS[date]:
            assert Path(f).is_dir(), f
        with open(LOGS / f"log_{date}.txt", "w", encoding="utf-8") as log:
            subprocess.run([sys.executable, str(HERE / "photo_labels.py"), date, *RUNS[date], "--every", every, "--debug", "3"],
                           stdout=log, stderr=subprocess.STDOUT, cwd=HERE, env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
        print(date, (LOGS / f"log_{date}.txt").read_text(encoding="utf-8").strip().splitlines()[-1], flush=True)
