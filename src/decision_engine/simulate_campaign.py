import pandas as pd
import numpy as np
from pathlib import Path

ACTION_PATH = Path("outputs/action_list.csv")
OUT_PATH = Path("outputs/simulation_results.csv")

N_SIM = 1000
RANDOM_SEED = 42


def run_simulation(df: pd.DataFrame, n_sim: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    profits = []

    retained_value = df["CLV"].values * df["retention_effectiveness"].values
    cost = df["cost"].values
    save_prob = df["save_prob"].values

    for _ in range(n_sim):
        saved = rng.random(len(df)) < save_prob
        profit = np.where(saved, retained_value - cost, -cost).sum()
        profits.append(profit)

    return np.array(profits)


def main():
    df = pd.read_csv(ACTION_PATH)

    # Sanity check columns exist
    needed = {"CLV", "cost", "save_prob", "retention_effectiveness"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in action_list.csv: {missing}")

    profits = run_simulation(df, n_sim=N_SIM, seed=RANDOM_SEED)

    summary = {
        "n_customers": len(df),
        "n_simulations": N_SIM,
        "expected_profit_mean": profits.mean(),
        "profit_std": profits.std(ddof=1),
        "profit_min": profits.min(),
        "profit_p05": np.percentile(profits, 5),
        "profit_p50": np.percentile(profits, 50),
        "profit_p95": np.percentile(profits, 95),
        "profit_max": profits.max(),
        "prob_profitable": (profits > 0).mean()
    }

    print("\n=== Monte Carlo Simulation Summary (Retention-Adjusted) ===")
    print(f"Customers targeted: {summary['n_customers']}")
    print(f"Simulations: {summary['n_simulations']}")
    print(f"Expected profit (mean): £{summary['expected_profit_mean']:,.2f}")
    print(f"Profit std dev: £{summary['profit_std']:,.2f}")
    print(f"5th percentile profit: £{summary['profit_p05']:,.2f}")
    print(f"Median profit: £{summary['profit_p50']:,.2f}")
    print(f"95th percentile profit: £{summary['profit_p95']:,.2f}")
    print(f"Probability profitable: {summary['prob_profitable']*100:.2f}%")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).to_csv(OUT_PATH, index=False)
    print(f"\nSaved simulation summary to: {OUT_PATH}")


if __name__ == "__main__":
    main()
