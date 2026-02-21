import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/telco_churn.csv")
OUT_PATH = Path("data/processed/telco_clean.csv")

def clean_telco(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1) Strip spaces in TotalCharges (some rows are " ")
    df["TotalCharges"] = df["TotalCharges"].astype(str).str.strip()

    # 2) Convert TotalCharges to numeric; blanks become NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # 3) Handle missing TotalCharges:
    # In this dataset, missing TotalCharges usually happens when tenure == 0 (new customers).
    # We'll fill those with 0.0 (makes business sense: no accumulated charges yet).
    df.loc[df["tenure"] == 0, "TotalCharges"] = df.loc[df["tenure"] == 0, "TotalCharges"].fillna(0.0)

    # 4) If anything still missing, drop those rows (should be very few / none)
    df = df.dropna(subset=["TotalCharges"])

    # 5) Encode target: Churn Yes/No -> 1/0
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    return df

if __name__ == "__main__":
    # Ensure output folder exists
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(RAW_PATH)
    df_clean = clean_telco(df_raw)

    # Basic quality summary
    print("Raw shape:", df_raw.shape)
    print("Clean shape:", df_clean.shape)
    print("\nMissing values (clean):\n", df_clean.isna().sum().sort_values(ascending=False).head(10))
    print("\nChurn distribution (clean):\n", df_clean["Churn"].value_counts(normalize=True))

    # Save
    df_clean.to_csv(OUT_PATH, index=False)
    print(f"\nSaved clean dataset to: {OUT_PATH}")
