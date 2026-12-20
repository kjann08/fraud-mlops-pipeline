"""Train two models, track them in MLflow, and save the best one.

Run: python -m src.train
"""
import argparse
import json
import os
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import FEATURES, TARGET, generate, validate


def build_models(seed: int = 42) -> dict:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=5, class_weight="balanced",
            random_state=seed, n_jobs=-1,
        ),
    }


def train(
    df: pd.DataFrame,
    model_path: str = "models/model.joblib",
    metrics_path: str = "metrics.json",
    experiment: str = "fraud-detection",
    seed: int = 42,
    tracking_uri: str | None = None,
) -> dict:
    """Validate data, train all models, log runs to MLflow, save the best model."""
    quality = validate(df)  # stops the pipeline if the data is bad

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, stratify=df[TARGET], random_state=seed
    )

    # MLflow's SQLite backend keeps runs in a local mlflow.db file
    mlflow.set_tracking_uri(tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(experiment)
    results = {}
    fitted = {}
    for name, model in build_models(seed).items():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            proba = model.predict_proba(X_test)[:, 1]
            metrics = {
                "roc_auc": float(roc_auc_score(y_test, proba)),
                "pr_auc": float(average_precision_score(y_test, proba)),
            }
            mlflow.log_param("model_name", name)
            mlflow.log_param("rows", quality["rows"])
            mlflow.log_param("fraud_rate", quality["fraud_rate"])
            mlflow.log_metrics(metrics)
            results[name] = metrics
            fitted[name] = model

    # PR AUC is the better yardstick when fraud is rare
    best_name = max(results, key=lambda n: results[n]["pr_auc"])
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best_name], model_path)

    summary = {
        "best_model": best_name,
        "data_quality": quality,
        "results": results,
        "note": "Simulated data. Scores show the pipeline works, not real performance.",
    }
    Path(metrics_path).write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/transactions.csv")
    parser.add_argument("--rows", type=int, default=20000, help="rows to generate if no CSV")
    parser.add_argument("--model-path", default="models/model.joblib")
    parser.add_argument("--metrics-path", default="metrics.json")
    args = parser.parse_args()

    if Path(args.data).exists():
        df = pd.read_csv(args.data)
    else:
        df = generate(args.rows)
    summary = train(df, args.model_path, args.metrics_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
