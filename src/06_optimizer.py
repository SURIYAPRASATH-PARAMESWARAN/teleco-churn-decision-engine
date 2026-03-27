"""
06_optimizer.py — budget-constrained customer selection via 0/1 knapsack.

Why not greedy?
────────────────
The greedy approach (sort by profit, pick until budget exhausted) is suboptimal
when offer costs vary. Example: a £15 call blocks three £5 emails that together
yield more profit. The knapsack formulation finds the true optimum.

Implementation
──────────────
We use PuLP (open-source MILP solver) with a binary decision variable per
customer. Falls back to greedy if PuLP is not installed.

  maximise  Σ  expected_profit_i × x_i
  subject to  Σ  cost_i × x_i  ≤  BUDGET
              x_i ∈ {0, 1}

For a 7,000-customer dataset this solves in < 5 seconds on any laptop.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from config import OUT_DECISION, OUT_ACTION, BUDGET


# ── Knapsack solver ──────────────────────────────────────────────────────────

def knapsack_pulp(df: pd.DataFrame, budget: float) -> pd.DataFrame:
    """Exact 0/1 knapsack via PuLP MILP. Returns selected rows."""
    try:
        import pulp  # type: ignore
    except ImportError:
        print("PuLP not installed — falling back to greedy (pip install pulp)")
        return knapsack_greedy(df, budget)

    prob = pulp.LpProblem("retention_budget", pulp.LpMaximize)
    n = len(df)
    x = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(n)]

    profits = df["expected_profit"].values
    costs   = df["cost"].values

    # Objective
    prob += pulp.lpSum(profits[i] * x[i] for i in range(n))
    # Budget constraint
    prob += pulp.lpSum(costs[i]   * x[i] for i in range(n)) <= budget

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    selected_mask = np.array([pulp.value(x[i]) for i in range(n)]) > 0.5
    return df[selected_mask].copy()


def knapsack_greedy(df: pd.DataFrame, budget: float) -> pd.DataFrame:
    """Greedy fallback — best-value-first until budget exhausted."""
    df = df.sort_values("expected_profit", ascending=False)
    total_cost, rows = 0.0, []
    for _, row in df.iterrows():
        if total_cost + row["cost"] <= budget:
            rows.append(row)
            total_cost += row["cost"]
    return pd.DataFrame(rows)


def optimise(df: pd.DataFrame, budget: float, method: str = "knapsack") -> pd.DataFrame:
    """
    Select customers that maximise expected profit under budget.

    Parameters
    ----------
    df      : decision table (must have columns expected_profit, cost)
    budget  : campaign spend cap (£)
    method  : 'knapsack' (exact MILP) | 'greedy' (approximate)
    """
    df = df[df["expected_profit"] > 0].copy()
    if method == "greedy":
        return knapsack_greedy(df, budget)
    return knapsack_pulp(df, budget)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    OUT_ACTION.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(OUT_DECISION)
    selected = optimise(df, BUDGET)

    total_cost   = selected["cost"].sum()
    total_profit = selected["expected_profit"].sum()
    roi          = total_profit / total_cost if total_cost > 0 else float("nan")

    print(f"\n{'─'*45}")
    print(f"Budget          : £{BUDGET:,.0f}")
    print(f"Customers chosen: {len(selected):,}")
    print(f"Total spend     : £{total_cost:,.2f}")
    print(f"Expected profit : £{total_profit:,.2f}")
    print(f"ROI             : {roi:.2f}x")
    print(f"{'─'*45}\n")

    print("Offer mix:")
    print(selected["offer_type"].value_counts().to_string())

    selected.to_csv(OUT_ACTION, index=False)
    print(f"\nSaved action list → {OUT_ACTION}")


if __name__ == "__main__":
    main()