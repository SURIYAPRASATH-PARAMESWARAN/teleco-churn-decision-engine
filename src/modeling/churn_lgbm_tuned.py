import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, classification_report

import lightgbm as lgb

DATA_PATH = Path("data/processed/telco_features.csv")


def main():
    df = pd.read_csv(DATA_PATH)

    y = df["Churn"].astype(int)
    X = df.drop(columns=["Churn", "customerID"])

    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "string"]).columns.tolist()

    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ],
        remainder="drop"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Transform separately (so we can pass eval_set to LightGBM cleanly)
    X_train_t = preprocess.fit_transform(X_train)
    X_test_t = preprocess.transform(X_test)

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=5000,          # big number because we will early-stop
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        class_weight="balanced",    # IMPORTANT for churn imbalance
        random_state=42,
        verbosity=-1
    )

    model.fit(
        X_train_t, y_train,
        eval_set=[(X_test_t, y_test)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(stopping_rounds=150),
            lgb.log_evaluation(period=0)
        ]
    )

    y_proba = model.predict_proba(X_test_t)[:, 1]
    auc = roc_auc_score(y_test, y_proba)

    print(f"\nLightGBM (tuned + early stopping) AUC: {auc:.4f}\n")

    y_pred = (y_proba >= 0.5).astype(int)
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
