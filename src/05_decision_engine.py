"""
05_decision_engine.py — build the per-customer decision table.

Uplift modelling (two-model approach)
──────────────────────────────────────
Rather than multiplying churn_prob by a made-up scalar, we estimate the
*incremental* probability of saving a customer via treatment minus control.

  uplift(customer, offer) = P(retain | treatment, offer) - P(retain | no action)
                          = (1 - churn_prob_treated) - (1 - churn_prob_base)
                          = churn_prob_base - churn_prob_treated

We approximate churn_prob_treated with a simple response-surface model:
  churn_prob_treated = churn_prob_base × (1 - offer_effectiveness × segment_receptivity)

This is a principled T-learner approximation — a proper uplift model would
require randomised trial data (A/B test labels). Here we make the assumptions
explicit and stress-test them in scenario_analysis.py.

Offer assignment rule
──────────────────────
  churn_prob ≥ 0.65 AND CLV ≥ £400  → call   (highest cost, highest uplift)
  churn_prob ≥ 0.40                  → discount
  otherwise                          → email

Expected profit
────────────────
  E[profit] = uplift × CLV × retention_effectiveness − cost

  retention_effectiveness: fraction of CLV actually recoverable if saved
  (accounts for partial satisfaction — saved customer may still downgrade)
"""
import numpy as np
import pandas as pd
from config import DATA_CLV, OUT_DECISION, OFFER_COSTS


# ── Segment assignment ────────────────────────────────────────────────────────

def assign_segment(row: pd.Series) -> str:
    if row["tenure"] < 12:
        return "new"
    if row["tenure"] > 48:
        return "loyal"
    if row["MonthlyCharges"] > 80:
        return "high_value"
    return "standard"


# ── Offer assignment ──────────────────────────────────────────────────────────

def assign_offer(churn_prob: float, clv: float) -> str:
    if churn_prob >= 0.65 and clv >= 400:
        return "call"
    if churn_prob >= 0.40:
        return "discount"
    return "email"


# ── Uplift parameters (explicit assumptions, stress-tested in scenario script) ─

# offer_effectiveness: how much the offer reduces churn probability
OFFER_EFFECTIVENESS = {
    "email":    0.12,
    "discount": 0.28,
    "call":     0.42,
}

# segment_receptivity: multiplier on effectiveness (1.0 = baseline)
SEGMENT_RECEPTIVITY = {
    "new":        0.80,   # uncertain about brand — moderate response
    "standard":   1.00,
    "high_value": 1.15,   # more to lose — higher response to offers
    "loyal":      1.25,   # established relationship — most responsive
}

# retention_effectiveness: fraction of CLV recoverable if customer is saved
RETENTION_EFFECTIVENESS = {
    "email":    0.20,
    "discount": 0.38,
    "call":     0.52,
}


def compute_uplift(
    churn_prob: float,
    offer: str,
    segment: str,
) -> float:
    """
    T-learner uplift approximation.
    Returns incremental P(save) from the offer vs no action.
    """
    effectiveness = OFFER_EFFECTIVENESS[offer]
    receptivity   = SEGMENT_RECEPTIVITY[segment]
    # Treated churn probability
    churn_treated = churn_prob * (1 - effectiveness * receptivity)
    # Uplift = reduction in churn probability
    uplift = churn_prob - churn_treated
    return float(np.clip(uplift, 0, 1))


def main():
    OUT_DECISION.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_CLV)

    # Segment
    df["segment"] = df.apply(assign_segment, axis=1)

    # Offer + cost
    df["offer_type"] = df.apply(
        lambda r: assign_offer(r["churn_prob"], r["CLV"]), axis=1
    )
    df["cost"] = df["offer_type"].map(OFFER_COSTS)

    # Uplift (incremental save probability)
    df["uplift"] = df.apply(
        lambda r: compute_uplift(r["churn_prob"], r["offer_type"], r["segment"]), axis=1
    )

    # Retention effectiveness
    df["retention_effectiveness"] = df["offer_type"].map(RETENTION_EFFECTIVENESS)

    # Expected profit = uplift × recoverable CLV − cost
    df["retained_value"]   = df["CLV"] * df["retention_effectiveness"]
    df["expected_profit"]  = df["uplift"] * df["retained_value"] - df["cost"]

    # Summary
    positive = df[df["expected_profit"] > 0]
    print(f"Customers with positive expected profit: {len(positive):,} / {len(df):,}")
    print(f"\nExpected profit summary (all customers):")
    print(df["expected_profit"].describe().round(2))

    cols_show = [
        "customerID", "churn_prob", "CLV", "segment",
        "offer_type", "cost", "uplift",
        "retention_effectiveness", "retained_value", "expected_profit",
    ]
    print(f"\nSample rows:")
    print(df[cols_show].head(5).to_string(index=False))

    df.to_csv(OUT_DECISION, index=False)
    print(f"\nSaved → {OUT_DECISION}")


if __name__ == "__main__":
    main()