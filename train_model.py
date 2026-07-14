"""Train and export the CIC-IDS2017 binary intrusion-detection model.

Run from this directory:
    python train_model.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "friday_data" / "friday_sample_30k.csv"
MODEL_PATH = BASE_DIR / "model.joblib"
SCHEMA_PATH = BASE_DIR / "feature_columns.json"
METRICS_PATH = BASE_DIR / "training_metrics.json"
SAMPLE_INPUT_PATH = BASE_DIR / "sample_input.csv"
SEED = 42


def load_training_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the notebook's sample and apply its inference-relevant cleaning."""
    if not path.exists():
        raise FileNotFoundError(f"Training data not found: {path}")

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.drop_duplicates().replace([np.inf, -np.inf], np.nan)

    if "Label" not in df.columns:
        raise KeyError("The training CSV must contain a Label column.")

    # source_file was dropped in the notebook and is not a network-flow feature.
    X = df.drop(columns=["Label", "source_file"], errors="ignore").copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    y = (df["Label"].astype(str).str.strip() != "BENIGN").astype(int)
    return X, y


def build_pipeline(feature_columns: list[str]) -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[("numeric", numeric_pipeline, feature_columns)],
        remainder="drop",
    )
    model = XGBClassifier(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=10,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=SEED,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def main() -> None:
    X, y = load_training_data(DATA_PATH)
    feature_columns = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    evaluation_pipeline = build_pipeline(feature_columns)
    evaluation_pipeline.fit(X_train, y_train)
    predictions = evaluation_pipeline.predict(X_test)
    probabilities = evaluation_pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "training_rows": int(len(X)),
        "feature_count": len(feature_columns),
        "test_f1": round(float(f1_score(y_test, predictions)), 6),
        "test_roc_auc": round(float(roc_auc_score(y_test, probabilities)), 6),
        "class_counts": {"benign": int((y == 0).sum()), "attack": int((y == 1).sum())},
    }
    print(json.dumps(metrics, indent=2))
    print(classification_report(y_test, predictions, target_names=["Benign", "Attack"]))

    # Refit on all available sample records before publishing the inference model.
    final_pipeline = build_pipeline(feature_columns)
    final_pipeline.fit(X, y)
    joblib.dump(
        {
            "model": final_pipeline,
            "feature_columns": feature_columns,
            "labels": {0: "Benign", 1: "Attack"},
            "metadata": metrics,
        },
        MODEL_PATH,
    )
    SCHEMA_PATH.write_text(json.dumps(feature_columns, indent=2), encoding="utf-8")
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    # A schema-correct, label-free example that can safely be committed for app users.
    X.head(10).to_csv(SAMPLE_INPUT_PATH, index=False)
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved sample input: {SAMPLE_INPUT_PATH}")


if __name__ == "__main__":
    main()
