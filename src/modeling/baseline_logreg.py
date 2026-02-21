import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report

DATA_PATH = Path("data/processed/telco_clean.csv")


def main():
    # Load clean data
    df = pd.read_csv(DATA_PATH)

    # Separate target
    y = df["Churn"]
    X = df.drop(columns=["Churn", "customerID"])  # ID not useful for modeling

    # Explicit dtype selection (avoids pandas warning)
    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "string"]).columns.tolist()

    # Preprocessing:
    # - One-hot encode categorical cols
    # - Scale numeric cols (important for logistic regression convergence)
    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )

    # Logistic regression pipeline
    model = Pipeline(
        steps=[
            ("prep", preprocess),
            ("clf", LogisticRegression(max_iter=5000, solver="lbfgs")),
        ]
    )

    # Stratified split to keep churn ratio similar
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train
    model.fit(X_train, y_train)

    # Predict probabilities
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Evaluate AUC (ranking quality)
    auc = roc_auc_score(y_test, y_pred_proba)
    print(f"\nBaseline Logistic Regression AUC: {auc:.4f}\n")

    # Classification report at threshold 0.5
    y_pred = (y_pred_proba >= 0.5).astype(int)
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
