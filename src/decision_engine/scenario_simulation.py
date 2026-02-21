import pandas as pd
import numpy as np
from pathlib import Path

DECISION_PATH = Path("outputs/decision_table.csv")
OUT_PATH = Path("outputs/scenario_results.csv")

BUDGETS = [5000, 10000, 20000]
MARGIN_SCENARIOS = [0.7, 0.5, 0.3]
PERSUASION_MULTIPLIERS = [1.0, 0.75, 0.5]  # weaken persuasion to stress test

N_SIM = 1000
SEED = 42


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


def simulate(df, n_sim=1000, seed=42):
    rng = np.random.default_rng(seed)
    profits = []

    for _ in range(n_sim):
        saved = rng.random(len(df)) < df["save_prob"].values
        profit = np.where(saved, df["CLV"].values - df["cost"].values, -df["cost"].values).sum()
        profits.append(profit)

    profits = np.array(profits)
    return {
        "profit_mean": profits.mean(),
        "profit_std": profits.std(ddof=1),
        "profit_p05": np.percentile(profits, 5),
        "profit_p50": np.percentile(profits, 50),
        "profit_p95": np.percentile(profits, 95),
        "prob_profitable": (profits > 0).mean()
    }


def main():
    base = pd.read_csv(DECISION_PATH)

    results = []

    for margin in MARGIN_SCENARIOS:
        for pmult in PERSUASION_MULTIPLIERS:
            df = base.copy()

            # Adjust CLV linearly with margin assumption
            df["CLV_adj"] = df["CLV"] * (margin / 0.7)

            # Adjust save probability strength
            df["save_prob_adj"] = np.clip(df["save_prob"] * pmult, 0, 1)

            # Recompute expected profit
            df["expected_profit_adj"] = (df["save_prob_adj"] * df["CLV_adj"]) - df["cost"]

            # Rename to reuse optimizer/simulator
            df2 = df.copy()
            df2["CLV"] = df2["CLV_adj"]
            df2["save_prob"] = df2["save_prob_adj"]
            df2["expected_profit"] = df2["expected_profit_adj"]

            for budget in BUDGETS:
                selected, total_cost = optimize(df2, budget)

                if len(selected) == 0:
                    results.append({
                        "margin_rate": margin,
                        "persuasion_multiplier": pmult,
                        "budget": budget,
                        "n_selected": 0,
                        "total_cost": 0,
                        "expected_profit_sum": 0,
                        "roi": np.nan,
                        "sim_profit_mean": 0,
                        "sim_profit_p05": 0,
                        "sim_profit_p95": 0,
                        "prob_profitable": 0
                    })
                    continue

                sim = simulate(selected, n_sim=N_SIM, seed=SEED)
                expected_profit_sum = selected["expected_profit"].sum()
                roi = expected_profit_sum / total_cost if total_cost > 0 else np.nan

                results.append({
                    "margin_rate": margin,
                    "persuasion_multiplier": pmult,
                    "budget": budget,
                    "n_selected": len(selected),
                    "total_cost": total_cost,
                    "expected_profit_sum": expected_profit_sum,
                    "roi": roi,
                    "sim_profit_mean": sim["profit_mean"],
                    "sim_profit_p05": sim["profit_p05"],
                    "sim_profit_p95": sim["profit_p95"],
                    "prob_profitable": sim["prob_profitable"]
                })

    out = pd.DataFrame(results)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_PATH, index=False)

    # Print a nice subset
    print("\nSaved scenario results to:", OUT_PATH)
    print("\nTop 10 rows by sim_profit_mean:")
    print(out.sort_values("sim_profit_mean", ascending=False).head(10))


if __name__ == "__main__":
    main()
