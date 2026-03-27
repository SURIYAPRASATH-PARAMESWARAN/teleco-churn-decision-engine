"""
09_scenario_analysis.py — stress-test profit across margin and uplift scenarios.

Varies two key assumptions independently:
  - margin_rate      : gross margin on revenue (base: 0.70)
  - uplift_scale     : multiplier on all uplift estimates (base: 1.0)

For each combination × each budget, runs the full optimise → simulate pipeline.
"""
import importlib.util
import sys
import numpy as np
import pandas as pd
from pathlib import Path

# ── portable same-folder imports ─────────────────────────────────────────────
def _load(name, filename):
    src_dir = Path(__file__).parent
    spec = importlib.util.spec_from_file_location(name, src_dir / filename)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

_opt = _load("optimizer",   "06_optimizer.py")
_sim = _load("simulation",  "07_simulation.py")

optimise       = _opt.optimise
run_simulation = _sim.run_simulation
summarise      = _sim.summarise

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    OUT_DECISION, OUT_SCENARIO,
    BUDGETS_SWEEP, MARGIN_RATE,
    SCENARIO_MARGINS, SCENARIO_UPLIFT_SCALES,
    N_SIM, RANDOM_SEED,
)


def apply_scenario(df: pd.DataFrame, margin: float, uplift_scale: float) -> pd.DataFrame:
    df = df.copy()
    margin_adj   = margin / MARGIN_RATE        # relative adjustment
    df["CLV"]    = df["CLV"] * margin_adj
    df["retained_value"] = df["retained_value"] * margin_adj
    df["uplift"] = np.clip(df["uplift"] * uplift_scale, 0, 1)
    df["expected_profit"] = df["uplift"] * df["retained_value"] - df["cost"]
    return df


def main():
    OUT_SCENARIO.parent.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(OUT_DECISION)
    rows = []

    total = len(SCENARIO_MARGINS) * len(SCENARIO_UPLIFT_SCALES) * len(BUDGETS_SWEEP)
    done  = 0

    for margin in SCENARIO_MARGINS:
        for uplift_scale in SCENARIO_UPLIFT_SCALES:
            scenario_df = apply_scenario(base, margin, uplift_scale)

            for budget in BUDGETS_SWEEP:
                selected = optimise(scenario_df, budget, method="greedy")  # fast for grid
                if len(selected) == 0:
                    continue
                spend   = selected["cost"].sum()
                profits = run_simulation(selected, n_sim=N_SIM, seed=RANDOM_SEED)
                stats   = summarise(profits, spend)

                rows.append({
                    "margin_rate":    margin,
                    "uplift_scale":   uplift_scale,
                    "budget":         budget,
                    "n_selected":     len(selected),
                    "spend":          round(spend, 2),
                    "mean_profit":    stats["mean_profit"],
                    "p05_profit":     stats["p05_profit"],
                    "p95_profit":     stats["p95_profit"],
                    "prob_profitable":stats["prob_profitable"],
                    "roi_mean":       stats["roi_mean"],
                })
                done += 1
                print(f"  {done}/{total}  margin={margin}  uplift_scale={uplift_scale}  budget=£{budget:,}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_SCENARIO, index=False)

    print(f"\nScenario grid complete — {len(out)} rows")
    print("\nTop 5 scenarios by mean profit:")
    print(out.nlargest(5, "mean_profit")[
        ["margin_rate","uplift_scale","budget","mean_profit","roi_mean","prob_profitable"]
    ].to_string(index=False))

    print(f"\nSaved → {OUT_SCENARIO}")


if __name__ == "__main__":
    main()