import pandas as pd
import numpy as np
from pathlib import Path

DECISION_PATH = Path("outputs/decision_table.csv")

OUT_PROFIT_CURVE = Path("outputs/profit_curve.csv")
OUT_BUDGET_CURVE = Path("outputs/budget_curve.csv")

BUDGETS = [5000, 10000, 20000]


def optimize(df, budget):
    df = df[df["expected_profit"] > 0].copy()
    df = df.sort_values("expected_profit", ascending=False)

    total_cost = 0
    selected = []

    for _, row in df.iterrows():
        if total_cost + row["cost"] > budget:
            break
        selected.append(row)
        total_cost += row["cost"]

    out = pd.DataFrame(selected)
    return out, total_cost


def main():
    df = pd.read_csv(DECISION_PATH)
    df = df[df["expected_profit"] > 0].copy()
    df = df.sort_values("expected_profit", ascending=False)

    # -------- Profit curve vs N targeted (for a fixed budget=10k) --------
    budget = 10000
    selected, total_cost = optimize(df, budget)

    # cumulative profits by rank
    selected = selected.reset_index(drop=True)
    selected["rank"] = selected.index + 1
    selected["cum_cost"] = selected["cost"].cumsum()
    selected["cum_expected_profit"] = selected["expected_profit"].cumsum()
    selected["cum_roi"] = selected["cum_expected_profit"] / selected["cum_cost"]

    profit_curve = selected[["rank", "cum_cost", "cum_expected_profit", "cum_roi"]].copy()

    OUT_PROFIT_CURVE.parent.mkdir(parents=True, exist_ok=True)
    profit_curve.to_csv(OUT_PROFIT_CURVE, index=False)

    print(f"Saved profit curve to: {OUT_PROFIT_CURVE}")
    print(profit_curve.head())
    print("\nProfit curve tail:")
    print(profit_curve.tail())

    # -------- ROI curve vs budget --------
    budget_rows = []
    for b in BUDGETS:
        sel, cost = optimize(df, b)
        exp_profit = sel["expected_profit"].sum()
        roi = exp_profit / cost if cost > 0 else np.nan

        budget_rows.append({
            "budget": b,
            "n_selected": len(sel),
            "total_cost": cost,
            "expected_profit": exp_profit,
            "roi": roi
        })

    budget_curve = pd.DataFrame(budget_rows)
    budget_curve.to_csv(OUT_BUDGET_CURVE, index=False)

    print(f"\nSaved budget curve to: {OUT_BUDGET_CURVE}")
    print(budget_curve)


if __name__ == "__main__":
    main()
