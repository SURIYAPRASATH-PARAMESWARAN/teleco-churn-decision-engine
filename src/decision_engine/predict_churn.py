import pandas as pd
from pathlib import Path

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

DATA_PATH = Path("data/processed/telco_features.csv")
OUT_PATH = Path("outputs/churn_probs.csv")


def build_base_model(X):
    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "string"]).columns.tolist()

    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )

    base = Pipeline(
        steps=[
            ("prep", preprocess),
            ("clf", LogisticRegression(max_iter=5000, solver="lbfgs"))
        ]
    )
    return base


def main():
    df = pd.read_csv(DATA_PATH)

    y = df["Churn"].astype(int)
    X = df.drop(columns=["Churn"])

    customer_ids = X["customerID"].copy()
    X = X.drop(columns=["customerID"])

    base_model = build_base_model(X)

    # Sigmoid calibration (best from your results)
    cal_model = CalibratedClassifierCV(base_model, method="sigmoid", cv=3)
    cal_model.fit(X, y)

    churn_prob = cal_model.predict_proba(X)[:, 1]

    out = pd.DataFrame({
        "customerID": customer_ids,
        "churn_prob": churn_prob
    })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_PATH, index=False)

    print(out.head())
    print(f"\nSaved churn probabilities to: {OUT_PATH}")
    print("churn_prob summary:\n", out["churn_prob"].describe())


if __name__ == "__main__":
    main()
