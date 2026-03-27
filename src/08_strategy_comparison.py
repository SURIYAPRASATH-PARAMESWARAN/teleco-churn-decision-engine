"""
08_strategy_comparison.py — benchmark decision engine vs naive baselines.

Strategies
───────────
  1. Decision Engine   — knapsack-optimised by expected profit
  2. Highest churn     — sort by churn_prob descending (common industry default)
  3. Highest CLV       — sort by CLV descending (value-only, ignores risk)
  4. Random            — random selection (control baseline)

Each strategy uses the same budget and the same simulation parameters.
"""
import importlib.util
import sys
import numpy as np
import pandas as pd
from pathlib import Path

# ── portable same-folder imports (works when run from any working directory) ─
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
from config import OUT_DECISION, OUT_STRATEGY, BUDGET, N_SIM, RANDOM_SEED


def select_greedy_by(df: pd.DataFrame, sort_col: str, budget: float) -> pd.DataFrame:
    """Select customers greedily sorted by sort_col (descending)."""
    df = df[df["expected_profit"] > 0].sort_values(sort_col, ascending=False)
    total_cost, rows = 0.0, []
    for _, row in df.iterrows():
        if total_cost + row["cost"] <= budget:
            rows.append(row)
            total_cost += row["cost"]
    return pd.DataFrame(rows)


def main():
    OUT_STRATEGY.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(OUT_DECISION)

    strategies = {
        "Decision Engine (knapsack)": optimise(df, BUDGET, method="knapsack"),
        "Highest Churn First":        select_greedy_by(df, "churn_prob", BUDGET),
        "Highest CLV First":          select_greedy_by(df, "CLV",        BUDGET),
        "Random Targeting":           df[df["expected_profit"] > 0].sample(
                                          frac=1, random_state=RANDOM_SEED
                                      ).pipe(lambda d: select_greedy_by(d, "expected_profit", BUDGET)),
    }

    results = []
    for name, sel in strategies.items():
        if len(sel) == 0:
            continue
        spend   = sel["cost"].sum()
        profits = run_simulation(sel, n_sim=N_SIM, seed=RANDOM_SEED)
        stats   = summarise(profits, spend)
        results.append({
            "strategy":        name,
            "n_selected":      len(sel),
            "spend":           round(spend, 2),
            "mean_profit":     stats["mean_profit"],
            "p05_profit":      stats["p05_profit"],
            "p95_profit":      stats["p95_profit"],
            "prob_profitable": stats["prob_profitable"],
            "roi_mean":        stats["roi_mean"],
        })

    out = pd.DataFrame(results).sort_values("mean_profit", ascending=False)

    print("\n=== Strategy Comparison ===")
    print(out.to_string(index=False))

    out.to_csv(OUT_STRATEGY, index=False)
    print(f"\nSaved → {OUT_STRATEGY}")


if __name__ == "__main__":
    main()