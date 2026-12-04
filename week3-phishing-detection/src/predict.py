"""
Inference module for predicting whether a URL is Safe or Phishing.
"""

import argparse
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd

from src.feature_extraction import (
    FEATURE_NAMES,
    explain_risk_indicators,
    extract_features,
    normalize_url,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "phishing_model.pkl"


@lru_cache(maxsize=1)
def load_model_bundle(model_path: Path = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """Load and cache the trained model bundle from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. Run `python -m src.train_model` first."
        )
    return joblib.load(model_path)


def predict_url(url: str, model_path: Path = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """
    Predict whether `url` is Safe or Phishing.

    Returns a dictionary containing:
      - url: normalized URL string
      - prediction: 'Safe' or 'Phishing'
      - label: 0 (Safe) or 1 (Phishing)
      - confidence: predicted class probability percentage (0-100)
      - phishing_probability: probability of phishing class percentage (0-100)
      - model_name: name of the loaded classifier
      - features: extracted feature dictionary
      - risk_indicators: human-readable risk explanations
    """
    normalized = normalize_url(url)
    if not normalized:
        raise ValueError("URL must not be empty.")

    bundle = load_model_bundle(model_path)
    model = bundle["model"]
    feature_names = bundle.get("feature_names", FEATURE_NAMES)

    features = extract_features(normalized)
    feature_df = pd.DataFrame([features], columns=feature_names)

    probs = model.predict_proba(feature_df)[0]
    safe_prob = float(probs[0]) * 100.0
    phishing_prob = float(probs[1]) * 100.0
    pred_label = 1 if phishing_prob >= 50.0 else 0
    prediction = "Phishing" if pred_label == 1 else "Safe"
    confidence = phishing_prob if pred_label == 1 else safe_prob

    return {
        "url": normalized,
        "prediction": prediction,
        "label": pred_label,
        "confidence": round(confidence, 2),
        "phishing_probability": round(phishing_prob, 2),
        "model_name": bundle.get("model_name", "Classifier"),
        "features": features,
        "risk_indicators": explain_risk_indicators(features),
    }


def main() -> None:
    """Run CLI prediction on a provided --url or built-in sample URLs."""
    parser = argparse.ArgumentParser(description="Predict whether a URL is Safe or Phishing.")
    parser.add_argument("--url", type=str, default=None, help="URL to analyze.")
    args = parser.parse_args()

    samples = (
        [args.url]
        if args.url
        else [
            "https://docs.python.org/3/library/urllib.parse.html",
            "https://github.com/login",
            "http://paypal.com.secure-verify-login-42.tk/login/confirm?session=88412",
            "http://192.168.45.12/apple/verify.php?id=98211&secure=true",
        ]
    )

    for sample in samples:
        res = predict_url(sample)
        print(f"\nURL       : {res['url']}")
        print(f"Verdict   : {res['prediction']} ({res['confidence']:.2f}% confidence)")
        print("Indicators:")
        for item in res["risk_indicators"]:
            print(f"  - {item}")


if __name__ == "__main__":
    main()
