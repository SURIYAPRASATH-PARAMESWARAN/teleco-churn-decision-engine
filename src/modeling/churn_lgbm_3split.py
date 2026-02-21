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
        ]
    )

    # 1) Train+Temp, Test split
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2) Train, Valid split (from train_full)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_full, y_train_full, test_size=0.25, random_state=42, stratify=y_train_full
    )
    # => final: Train 60%, Valid 20%, Test 20%

    X_train_t = preprocess.fit_transform(X_train)
    X_valid_t = preprocess.transform(X_valid)
    X_test_t = preprocess.transform(X_test)

    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=10000,
        learning_rate=0.02,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=42,
        verbosity=-1
        # NOTE: no class_weight here yet; we’ll handle threshold later instead
    )

    model.fit(
        X_train_t, y_train,
        eval_set=[(X_valid_t, y_valid)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(stopping_rounds=300),
            lgb.log_evaluation(period=0)
        ]
    )

    # Evaluate on TEST
    y_proba = model.predict_proba(X_test_t)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    print(f"\nLightGBM (3-way split) TEST AUC: {auc:.4f}\n")

    y_pred = (y_proba >= 0.5).astype(int)
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
