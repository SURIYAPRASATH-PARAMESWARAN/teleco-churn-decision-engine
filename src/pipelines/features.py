import pandas as pd
import numpy as np
from pathlib import Path

IN_PATH = Path("data/processed/telco_clean.csv")
OUT_PATH = Path("data/processed/telco_features.csv")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Tenure features ---
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=["0-1yr", "1-2yr", "2-4yr", "4-6yr"]
    )

    df["log_tenure"] = np.log1p(df["tenure"])

    # --- Service count (how many products they use) ---
    service_cols = [
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]

    df["service_count"] = (
        df[service_cols]
        .apply(lambda x: (x != "No").sum(), axis=1)
    )

    # --- Billing pressure (high spend early = risk) ---
    df["billing_pressure"] = df["MonthlyCharges"] / (df["tenure"] + 1)

    # --- Contract risk flags ---
    df["is_month_to_month"] = (df["Contract"] == "Month-to-month").astype(int)
    df["is_two_year_contract"] = (df["Contract"] == "Two year").astype(int)

    # --- Payment risk ---
    df["uses_electronic_check"] = (df["PaymentMethod"] == "Electronic check").astype(int)

    # --- Engagement depth (premium services) ---
    engagement_cols = ["OnlineSecurity", "TechSupport", "StreamingTV", "StreamingMovies"]
    df["engagement_depth"] = (
        df[engagement_cols]
        .apply(lambda x: (x == "Yes").sum(), axis=1)
    )

    return df


if __name__ == "__main__":
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(IN_PATH)
    df_feat = add_features(df)

    print("New columns added:\n", [c for c in df_feat.columns if c not in df.columns])
    print("\nFeature dataset shape:", df_feat.shape)

    df_feat.to_csv(OUT_PATH, index=False)
    print(f"\nSaved feature dataset to: {OUT_PATH}")
