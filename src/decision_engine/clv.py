import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/processed/telco_features.csv")
OUT_PATH = Path("data/processed/telco_clv.csv")


def estimate_expected_months(row):
    # Simple business logic:
    # Month-to-month = risky → low future months
    # 1-year contract → medium
    # 2-year contract → high
    if row["Contract"] == "Month-to-month":
        return 6
    elif row["Contract"] == "One year":
        return 12
    else:
        return 24


def main():
    df = pd.read_csv(DATA_PATH)

    MARGIN_RATE = 0.7
    DISCOUNT_FACTOR = 0.95

    df["expected_remaining_months"] = df.apply(estimate_expected_months, axis=1)

    df["CLV"] = (
        df["MonthlyCharges"]
        * df["expected_remaining_months"]
        * MARGIN_RATE
        * DISCOUNT_FACTOR
    )

    print("CLV summary:")
    print(df["CLV"].describe())

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved dataset with CLV to: {OUT_PATH}")


if __name__ == "__main__":
    main()
