"""
run_pipeline.py — execute the full retention engine pipeline end to end.

Usage
─────
  python run_pipeline.py               # full run
  python run_pipeline.py --from 03     # resume from churn model onwards
  python run_pipeline.py --only 07     # run simulation step only
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC  = ROOT / "src"

# Make project root available to all child modules (for config.py)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

STEPS = [
    ("01", "01_clean.py",               "Data cleaning"),
    ("02", "02_features.py",            "Feature engineering"),
    ("03", "03_churn_model.py",         "Churn model (LightGBM + calibration)"),
    ("04", "04_clv.py",                 "CLV estimation"),
    ("05", "05_decision_engine.py",     "Decision engine (uplift)"),
    ("06", "06_optimizer.py",           "Budget optimiser (knapsack)"),
    ("07", "07_simulation.py",          "Monte Carlo simulation"),
    ("08", "08_strategy_comparison.py", "Strategy comparison"),
    ("09", "09_scenario_analysis.py",   "Scenario stress-test"),
    ("10", "10_plots.py",                "Generate report figures"),
]


def load_and_run(filename: str):
    """Load src/<filename> by file path and call its main()."""
    filepath = SRC / filename
    module_name = filepath.stem   # e.g. '01_clean' — used as internal key only

    spec = importlib.util.spec_from_file_location(module_name, filepath)
    mod  = importlib.util.module_from_spec(spec)

    # Register in sys.modules so relative imports inside the file resolve
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)

    if not hasattr(mod, "main"):
        raise AttributeError(
            f"{filename} has no main() function. "
            f"Make sure it defines 'def main():' at module level."
        )
    mod.main()


def run_step(filename: str, label: str):
    print(f"\n{'═'*55}")
    print(f"  {label}")
    print(f"{'═'*55}")
    t0 = time.time()
    load_and_run(filename)
    print(f"  ✓ Done in {time.time() - t0:.1f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="from_step", default="01",
                        help="Run from this step number (e.g. --from 03)")
    parser.add_argument("--only", dest="only_step", default=None,
                        help="Run only this step number (e.g. --only 07)")
    args = parser.parse_args()

    for num, filename, label in STEPS:
        if args.only_step and num != args.only_step:
            continue
        if not args.only_step and num < args.from_step:
            print(f"  Skipping {num} ({label})")
            continue
        run_step(filename, f"Step {num} — {label}")

    print(f"\n{'═'*55}")
    print("  Pipeline complete.")
    print(f"{'═'*55}\n")


if __name__ == "__main__":
    main()