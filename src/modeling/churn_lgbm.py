import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
import lightgbm as lgb

DATA_PATH = Path("data/processed/telco_features.csv")


def main():
    df = pd.read_csv(DATA_PATH)

    y = df["Churn"]
    X = df.drop(columns=["Churn", "customerID"])

    # Convert categorical columns for LightGBM
    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    for c in cat_cols:
        X[c] = X[c].astype("category")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1   # <- controls logging instead of 'verbose' in fit
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        eval_metric="auc"
    )

    y_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_proba)

    print(f"\nLightGBM AUC: {auc:.4f}\n")

    y_pred = (y_proba >= 0.5).astype(int)
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
