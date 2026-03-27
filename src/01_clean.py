"""
01_clean.py — load raw Telco CSV, fix types, encode target, save clean file.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from config import DATA_RAW, DATA_CLEAN


def clean_telco(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )
    df.loc[df["tenure"] == 0, "TotalCharges"] = df.loc[
        df["tenure"] == 0, "TotalCharges"
    ].fillna(0.0)
    df = df.dropna(subset=["TotalCharges"])
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)
    return df


def main():
    DATA_CLEAN.parent.mkdir(parents=True, exist_ok=True)
    raw   = pd.read_csv(DATA_RAW)
    clean = clean_telco(raw)
    clean.to_csv(DATA_CLEAN, index=False)
    print(f"Raw  : {raw.shape}  →  Clean: {clean.shape}")
    print(f"Churn rate : {clean['Churn'].mean():.2%}")
    print(f"Saved → {DATA_CLEAN}")


if __name__ == "__main__":
    main()