"""
04_clv.py — survival-adjusted Customer Lifetime Value.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from config import DATA_FEATURES, OUT_PROBS, DATA_CLV, MARGIN_RATE, DISCOUNT_RATE, MONTHS_PER_YEAR


def compute_clv(monthly_charges, churn_prob, margin=MARGIN_RATE, annual_discount=DISCOUNT_RATE):
    monthly_discount   = (1 + annual_discount) ** (1 / MONTHS_PER_YEAR) - 1
    monthly_churn_rate = np.clip(churn_prob / MONTHS_PER_YEAR, 1e-4, 1.0)
    expected_months    = 1.0 / (monthly_churn_rate + monthly_discount)
    return (monthly_charges * margin * expected_months).round(2)


def main():
    DATA_CLV.parent.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(DATA_FEATURES)
    probs    = pd.read_csv(OUT_PROBS)
    df       = features.merge(probs, on="customerID")
    df["CLV"] = compute_clv(df["MonthlyCharges"], df["churn_prob"])
    print("CLV summary (£):")
    print(df["CLV"].describe().round(2))
    print(f"\nMedian CLV : £{df['CLV'].median():,.2f}")
    df.to_csv(DATA_CLV, index=False)
    print(f"Saved → {DATA_CLV}")


if __name__ == "__main__":
    main()