import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss

DATA_PATH = Path("data/processed/telco_features.csv")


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
    X = df.drop(columns=["Churn", "customerID"])

    # Split: Train+Calibrate vs Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    base_model = build_base_model(X_train)

    # Fit base model
    base_model.fit(X_train, y_train)
    base_proba = base_model.predict_proba(X_test)[:, 1]

    base_auc = roc_auc_score(y_test, base_proba)
    base_brier = brier_score_loss(y_test, base_proba)

    print("\n=== Base LogReg (engineered features) ===")
    print(f"AUC:   {base_auc:.4f}")
    print(f"Brier: {base_brier:.4f} (lower is better)")

    # Calibrate with sigmoid (Platt scaling)
    sigmoid_cal = CalibratedClassifierCV(base_model, method="sigmoid", cv=3)
    sigmoid_cal.fit(X_train, y_train)
    sig_proba = sigmoid_cal.predict_proba(X_test)[:, 1]

    sig_auc = roc_auc_score(y_test, sig_proba)
    sig_brier = brier_score_loss(y_test, sig_proba)

    print("\n=== Calibrated (sigmoid) ===")
    print(f"AUC:   {sig_auc:.4f}")
    print(f"Brier: {sig_brier:.4f} (lower is better)")

    # Calibrate with isotonic (more flexible)
    iso_cal = CalibratedClassifierCV(base_model, method="isotonic", cv=3)
    iso_cal.fit(X_train, y_train)
    iso_proba = iso_cal.predict_proba(X_test)[:, 1]

    iso_auc = roc_auc_score(y_test, iso_proba)
    iso_brier = brier_score_loss(y_test, iso_proba)

    print("\n=== Calibrated (isotonic) ===")
    print(f"AUC:   {iso_auc:.4f}")
    print(f"Brier: {iso_brier:.4f} (lower is better)")


if __name__ == "__main__":
    main()
