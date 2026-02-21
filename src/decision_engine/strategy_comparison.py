import pandas as pd
import numpy as np
from pathlib import Path

DECISION_PATH = Path("outputs/decision_table.csv")

BUDGET = 10000
N_SIM = 1000
SEED = 42


def pick_under_budget(df):
    total_cost = 0
    selected = []
    for _, row in df.iterrows():
        if total_cost + row["cost"] > BUDGET:
            break
        selected.append(row)
        total_cost += row["cost"]
    return pd.DataFrame(selected), total_cost


def simulate(df):
    rng = np.random.default_rng(SEED)

    retained_value = df["CLV"].values * df["retention_effectiveness"].values
    cost = df["cost"].values
    save_prob = df["save_prob"].values

    profits = []
    for _ in range(N_SIM):
        saved = rng.random(len(df)) < save_prob
        profit = np.where(saved, retained_value - cost, -cost).sum()
        profits.append(profit)

    profits = np.array(profits)
    return profits.mean(), (profits > 0).mean()


def main():
    base = pd.read_csv(DECISION_PATH)

    # Strategy 1: Decision Engine (profit ranked)
    s1 = base[base["expected_profit"] > 0].sort_values("expected_profit", ascending=False)
    s1_sel, s1_cost = pick_under_budget(s1)
    s1_profit, s1_prob = simulate(s1_sel)

    # Strategy 2: Highest churn only
    s2 = base.sort_values("churn_prob", ascending=False)
    s2_sel, s2_cost = pick_under_budget(s2)
    s2_profit, s2_prob = simulate(s2_sel)

    # Strategy 3: Random
    s3 = base.sample(frac=1, random_state=SEED)
    s3_sel, s3_cost = pick_under_budget(s3)
    s3_profit, s3_prob = simulate(s3_sel)

    results = pd.DataFrame([
        {"strategy": "Decision Engine", "mean_profit": s1_profit, "prob_profitable": s1_prob, "cost_used": s1_cost, "n_selected": len(s1_sel)},
        {"strategy": "Highest Churn Only", "mean_profit": s2_profit, "prob_profitable": s2_prob, "cost_used": s2_cost, "n_selected": len(s2_sel)},
        {"strategy": "Random Targeting", "mean_profit": s3_profit, "prob_profitable": s3_prob, "cost_used": s3_cost, "n_selected": len(s3_sel)},
    ])

    print("\n=== Strategy Comparison (Retention-Adjusted Simulation Mean Profit) ===")
    print(results.sort_values("mean_profit", ascending=False))


if __name__ == "__main__":
    main()
