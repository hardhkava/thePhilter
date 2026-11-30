"""Run the full pipeline end to end:  python run_all.py
(about 2 hours on a 12-core laptop; step 4 is the slow one)"""
import runpy
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

STEPS = ["s01_load_sales", "s02_build_features", "s03_eda", "s04_train", "s05_analysis", "s06_app_assets"]

if __name__ == "__main__":
    start = sys.argv[1] if len(sys.argv) > 1 else STEPS[0]
    for step in STEPS[STEPS.index(start):]:
        t0 = time.time()
        print(f"\n=== {step} ===")
        runpy.run_path(str(SRC / f"{step}.py"), run_name="__main__")
        print(f"=== {step} finished in {time.time() - t0:.0f}s ===")
