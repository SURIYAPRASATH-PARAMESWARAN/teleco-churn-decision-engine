"""
02_features.py — derive behavioural and financial features from clean data.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from config import DATA_CLEAN, DATA_FEATURES

SERVICE_COLS = [
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
ENGAGEMENT_COLS = ["OnlineSecurity", "TechSupport", "StreamingTV", "StreamingMovies"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_tenure"]      = np.log1p(df["tenure"])
    df["tenure_bucket"]   = pd.cut(df["tenure"], bins=[0,12,24,48,72],
                                   labels=["0-1yr","1-2yr","2-4yr","4-6yr"], right=True)
    df["service_count"]   = df[SERVICE_COLS].apply(lambda r: (r != "No").sum(), axis=1)
    df["engagement_depth"]= df[ENGAGEMENT_COLS].apply(lambda r: (r == "Yes").sum(), axis=1)
    df["billing_pressure"]= df["MonthlyCharges"] / (df["tenure"] + 1)
    df["charges_ratio"]   = df["MonthlyCharges"] / (df["TotalCharges"] / (df["tenure"] + 1) + 1)
    df["is_month_to_month"]     = (df["Contract"] == "Month-to-month").astype(int)
    df["is_two_year"]           = (df["Contract"] == "Two year").astype(int)
    df["uses_electronic_check"] = (df["PaymentMethod"] == "Electronic check").astype(int)
    df["has_paperless_billing"] = (df["PaperlessBilling"] == "Yes").astype(int)
    df["mtm_x_highcharge"]      = df["is_month_to_month"] * (df["MonthlyCharges"] > 70).astype(int)
    df["tenure_x_services"]     = df["log_tenure"] * df["service_count"]
    return df


def main():
    DATA_FEATURES.parent.mkdir(parents=True, exist_ok=True)
    df      = pd.read_csv(DATA_CLEAN)
    df_feat = engineer_features(df)
    df_feat.to_csv(DATA_FEATURES, index=False)
    new_cols = [c for c in df_feat.columns if c not in df.columns]
    print(f"Added {len(new_cols)} features: {new_cols}")
    print(f"Dataset shape: {df_feat.shape}")
    print(f"Saved → {DATA_FEATURES}")


if __name__ == "__main__":
    main()