"""
Train and evaluate phishing URL classifiers, save the best model (`models/phishing_model.pkl`),
and export Confusion Matrix and Feature Importance plots.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.feature_extraction import FEATURE_NAMES, extract_features_batch

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "phishing_urls.csv"
MODELS_DIR = BASE_DIR / "models"


def load_and_clean_dataset(csv_path: Path) -> pd.DataFrame:
    """Load CSV, validate required columns (`url`, `label`), and drop nulls/duplicates."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Run `python data/generate_dataset.py` first."
        )

    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    if "url" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV must contain 'url' and 'label' columns.")

    df = df[["url", "label"]].dropna()
    df["url"] = df["url"].astype(str).str.strip()
    df = df[df["url"] != ""]
    df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)

    invalid_labels = set(df["label"].unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(f"Expected binary labels {{0, 1}}, found: {invalid_labels}")

    return df


def evaluate_model(
    model: Any, X_test: pd.DataFrame, y_test: pd.Series
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    metrics: Dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
    }
    return metrics, cm


def save_confusion_matrix_plot(cm: np.ndarray, output_path: Path, model_name: str) -> None:
    """Save a clean confusion matrix heatmap to `output_path`."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    classes = ["Legitimate (0)", "Phishing (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=classes,
        yticklabels=classes,
        title=f"Confusion Matrix — {model_name}",
        ylabel="Actual Label",
        xlabel="Predicted Label",
    )

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_feature_importance_plot(
    rf_model: RandomForestClassifier, output_path: Path
) -> None:
    """Plot and save Random Forest feature importances sorted descending."""
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.barh(
        [FEATURE_NAMES[i] for i in indices],
        importances[indices],
        color="#2563eb",
        edgecolor="#1e40af",
    )
    ax.set_title("Random Forest — URL Feature Importances")
    ax.set_xlabel("Relative Importance")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(data_path: Path = DEFAULT_DATA_PATH, models_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    """Run full preprocessing, feature extraction, model comparison, and artifact export."""
    df = load_and_clean_dataset(data_path)
    print(f"[Info] Loaded {len(df)} unique URLs from {data_path}")
    print(f"[Info] Label counts: {df['label'].value_counts().to_dict()}")

    X = extract_features_batch(df["url"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"[Info] Train size: {len(X_train)} | Test size: {len(X_test)}")

    candidates = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=16, random_state=42, n_jobs=-1
        ),
    }

    results: Dict[str, Dict[str, Any]] = {}
    cms: Dict[str, np.ndarray] = {}

    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        metrics, cm = evaluate_model(estimator, X_test, y_test)
        results[name] = metrics
        cms[name] = cm
        print(f"\n=== {name} ===")
        print(
            f"Accuracy : {metrics['accuracy']:.4f}\n"
            f"Precision: {metrics['precision']:.4f}\n"
            f"Recall   : {metrics['recall']:.4f}\n"
            f"F1-Score : {metrics['f1_score']:.4f}\n"
            f"ROC-AUC  : {metrics['roc_auc']:.4f}\n"
            f"Confusion Matrix: {metrics['confusion_matrix']}"
        )

    best_name = max(
        results,
        key=lambda n: (results[n]["f1_score"], results[n]["roc_auc"]),
    )
    best_model = candidates[best_name]

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "phishing_model.pkl"
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_names": FEATURE_NAMES,
            "metrics": results[best_name],
        },
        model_path,
    )

    summary = {
        "best_model": best_name,
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "models": results,
    }
    (models_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_confusion_matrix_plot(
        cms[best_name], models_dir / "confusion_matrix.png", best_name
    )
    save_feature_importance_plot(
        candidates["Random Forest"], models_dir / "feature_importance.png"
    )

    print(f"\n[Saved] Best model ({best_name}) -> {model_path}")
    print(f"[Saved] Plots & metrics -> {models_dir}")
    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for training."""
    parser = argparse.ArgumentParser(description="Train AI-Based Phishing URL Detector.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to CSV dataset with `url` and `label` columns.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate(data_path=args.data)
