import pandas as pd
from pathlib import Path

CLV_PATH = Path("data/processed/telco_clv.csv")
PROB_PATH = Path("outputs/churn_probs.csv")
OUT_PATH = Path("outputs/decision_table.csv")


def assign_segment(row):
    if row["tenure"] < 12:
        return "new_customer"
    elif row["tenure"] > 48:
        return "loyal"
    elif row["MonthlyCharges"] > 80:
        return "high_spender"
    else:
        return "standard"


def assign_offer_and_cost(row):
    # Strong offer only when risk is high AND value is worth it
    if row["churn_prob"] >= 0.6 and row["CLV"] >= 500:
        return "call", 15
    elif row["churn_prob"] >= 0.4:
        return "discount", 10
    else:
        return "email", 1



def persuasion_weight(segment, offer):
    base = {
        "new_customer": 0.3,
        "standard": 0.4,
        "high_spender": 0.5,
        "loyal": 0.6,
    }[segment]

    offer_boost = {
        "email": 0.8,
        "discount": 1.0,
        "call": 1.2,
    }[offer]

    return base * offer_boost


def main():
    df_clv = pd.read_csv(CLV_PATH)
    df_prob = pd.read_csv(PROB_PATH)

    df = df_clv.merge(df_prob, on="customerID")

    # Segment
    df["segment"] = df.apply(assign_segment, axis=1)

    # Offer + Cost
    offers = df.apply(assign_offer_and_cost, axis=1)
    df["offer_type"] = [o[0] for o in offers]
    df["cost"] = [o[1] for o in offers]

    # Persuasion weights
    df["persuasion_weight"] = df.apply(
        lambda r: persuasion_weight(r["segment"], r["offer_type"]), axis=1
    )

    # Save probability (uplift proxy)
    df["save_prob"] = df["churn_prob"] * df["persuasion_weight"]

    # ✅ NEW: retention effectiveness (how much CLV we actually retain if saved)
    retention_effect = {
         "email": 0.20,
         "discount": 0.35,
         "call": 0.45
}
    df["retention_effectiveness"] = df["offer_type"].map(retention_effect)

    # ✅ NEW: expected profit uses retained value, not full CLV
    df["expected_profit"] = (
        df["save_prob"] * df["CLV"] * df["retention_effectiveness"]
    ) - df["cost"]

    print(df[["customerID", "churn_prob", "CLV", "offer_type", "save_prob", "retention_effectiveness", "expected_profit"]].head())

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved decision table to: {OUT_PATH}")

    print("\nExpected profit summary:")
    print(df["expected_profit"].describe())


if __name__ == "__main__":
    main()
