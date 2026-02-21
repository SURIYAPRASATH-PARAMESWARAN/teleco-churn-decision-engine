import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, classification_report

from xgboost import XGBClassifier

DATA_PATH = Path("data/processed/telco_features.csv")


def main():
    print("✅ STARTED churn_xgb_3split.py")

    df = pd.read_csv(DATA_PATH)
    print("✅ loaded data", df.shape)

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

    # Train+Temp, Test
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train, Valid
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_full, y_train_full, test_size=0.25, random_state=42, stratify=y_train_full
    )

    X_train_t = preprocess.fit_transform(X_train)
    X_valid_t = preprocess.transform(X_valid)  # kept for future tuning
    X_test_t = preprocess.transform(X_test)

    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / max(pos, 1)
    print("✅ scale_pos_weight:", scale_pos_weight)

    # Reasonable model without early stopping
    model = XGBClassifier(
        n_estimators=600,          # keep moderate since no early stopping
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        min_child_weight=1,
        gamma=0.0,
        objective="binary:logistic",
        eval_metric="auc",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        tree_method="hist",
    )

    model.fit(X_train_t, y_train)

    y_proba = model.predict_proba(X_test_t)[:, 1]
    auc = roc_auc_score(y_test, y_proba)
    print(f"\nXGBoost TEST AUC: {auc:.4f}\n")

    y_pred = (y_proba >= 0.5).astype(int)
    print(classification_report(y_test, y_pred))

    print("✅ FINISHED churn_xgb_3split.py")


if __name__ == "__main__":
    main()
