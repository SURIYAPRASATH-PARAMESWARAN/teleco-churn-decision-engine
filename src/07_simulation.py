"""
07_simulation.py — Monte Carlo profit simulation with correlated market noise.

Why add a market shock term?
─────────────────────────────
Independent Bernoulli trials per customer assume all outcomes are uncorrelated.
In reality, macro factors (economic downturn, competitor pricing, network
outage) can shift ALL customers simultaneously. Ignoring this produces an
unrealistically tight confidence interval and 100 % profitable runs.

Model
──────
  For each simulation round s:
    1. Draw a market shock:  shock_s ~ Beta(α, β), mean ≈ 1.0, std ≈ σ_shock
       (Beta keeps shock in (0, ∞), symmetric around 1)
    2. Effective save prob:  p_eff_i = clip(uplift_i × shock_s, 0, 1)
    3. Draw outcome:         saved_i ~ Bernoulli(p_eff_i)
    4. Profit_i = saved_i × retained_value_i − cost_i

This produces realistic fat tails — the 5th percentile widens meaningfully.
"""
import numpy as np
import pandas as pd
from config import OUT_ACTION, OUT_SIM, N_SIM, RANDOM_SEED

SHOCK_ALPHA = 20.0   # Beta parameter — controls spread of market shock
SHOCK_BETA  = 20.0   # symmetric: mean=0.5 scaled to mean=1.0 via ×2


def run_simulation(
    df: pd.DataFrame,
    n_sim: int = N_SIM,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """
    Returns array of shape (n_sim,) with total portfolio profit per run.
    """
    rng = np.random.default_rng(seed)

    uplift          = df["uplift"].values
    retained_value  = df["retained_value"].values
    cost            = df["cost"].values

    profits = np.empty(n_sim)

    for s in range(n_sim):
        # Correlated market shock — Beta(α,β) × 2 centres around 1.0
        shock = rng.beta(SHOCK_ALPHA, SHOCK_BETA) * 2.0
        p_eff = np.clip(uplift * shock, 0.0, 1.0)
        saved = rng.random(len(df)) < p_eff
        profits[s] = np.where(saved, retained_value - cost, -cost).sum()

    return profits


def summarise(profits: np.ndarray, budget: float) -> dict:
    return {
        "n_simulations":       len(profits),
        "mean_profit":         round(profits.mean(), 2),
        "std_profit":          round(profits.std(ddof=1), 2),
        "p05_profit":          round(np.percentile(profits, 5), 2),
        "p25_profit":          round(np.percentile(profits, 25), 2),
        "median_profit":       round(np.percentile(profits, 50), 2),
        "p75_profit":          round(np.percentile(profits, 75), 2),
        "p95_profit":          round(np.percentile(profits, 95), 2),
        "prob_profitable":     round((profits > 0).mean(), 4),
        "roi_mean":            round(profits.mean() / budget, 4) if budget > 0 else None,
    }


def main():
    OUT_SIM.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(OUT_ACTION)

    required = {"uplift", "retained_value", "cost"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in action list: {missing}")

    budget  = df["cost"].sum()
    profits = run_simulation(df, n_sim=N_SIM, seed=RANDOM_SEED)
    stats   = summarise(profits, budget)

    print("\n=== Monte Carlo Simulation (with market shock) ===")
    print(f"Customers targeted   : {len(df):,}")
    print(f"Campaign spend       : £{budget:,.2f}")
    print(f"Simulations          : {stats['n_simulations']:,}")
    print(f"Mean profit          : £{stats['mean_profit']:,.2f}")
    print(f"Std dev              : £{stats['std_profit']:,.2f}")
    print(f"5th percentile       : £{stats['p05_profit']:,.2f}")
    print(f"Median               : £{stats['median_profit']:,.2f}")
    print(f"95th percentile      : £{stats['p95_profit']:,.2f}")
    print(f"Prob. profitable     : {stats['prob_profitable']*100:.1f}%")
    print(f"Mean ROI             : {stats['roi_mean']:.2f}x")

    pd.DataFrame([stats]).to_csv(OUT_SIM, index=False)
    print(f"\nSaved → {OUT_SIM}")


if __name__ == "__main__":
    main()