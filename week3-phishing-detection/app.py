"""
Clean, trust-focused Streamlit web interface for the AI-Based Phishing Detection System.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import predict_url

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"
CM_PLOT_PATH = MODELS_DIR / "confusion_matrix.png"
FI_PLOT_PATH = MODELS_DIR / "feature_importance.png"

st.set_page_config(
    page_title="AI Phishing URL Detector",
    page_icon="🛡️",
    layout="centered",
)

st.title("AI-Based Phishing Detection System")
st.caption(
    "Analyze any URL using lexical, structural, and domain-based machine learning features."
)

if "url_input" not in st.session_state:
    st.session_state["url_input"] = ""

col_sample1, col_sample2 = st.columns(2)
with col_sample1:
    if st.button("Load Safe Sample", use_container_width=True):
        st.session_state["url_input"] = "https://docs.python.org/3/library/urllib.parse.html"
with col_sample2:
    if st.button("Load Phishing Sample", use_container_width=True):
        st.session_state["url_input"] = (
            "http://paypal.com.secure-verify-login-42.tk/login/confirm?session=88412"
        )

url_text = st.text_input(
    "Enter URL to inspect",
    key="url_input",
    placeholder="https://example.com/login",
)

if st.button("Analyze URL", type="primary", use_container_width=True):
    if not url_text.strip():
        st.warning("Please enter a URL before analyzing.")
    else:
        try:
            result = predict_url(url_text)
        except FileNotFoundError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Could not analyze URL: {exc}")
        else:
            st.divider()
            if result["prediction"] == "Safe":
                st.success(
                    f"**Verdict: SAFE** — Confidence: **{result['confidence']:.2f}%** "
                    f"(Model: {result['model_name']})"
                )
            else:
                st.error(
                    f"**Verdict: PHISHING** — Confidence: **{result['confidence']:.2f}%** "
                    f"(Model: {result['model_name']})"
                )

            st.subheader("Risk Indicators")
            for indicator in result["risk_indicators"]:
                st.write(f"- {indicator}")

            st.subheader("Extracted URL Features")
            feature_rows = [
                {"Feature": key, "Value": val}
                for key, val in result["features"].items()
            ]
            st.dataframe(
                pd.DataFrame(feature_rows),
                use_container_width=True,
                hide_index=True,
            )

if METRICS_PATH.exists():
    with st.expander("Model Evaluation Summary"):
        metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        best_name = metrics_data["best_model"]
        best_metrics = metrics_data["models"][best_name]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{best_metrics['accuracy'] * 100:.2f}%")
        m2.metric("Precision", f"{best_metrics['precision'] * 100:.2f}%")
        m3.metric("Recall", f"{best_metrics['recall'] * 100:.2f}%")
        m4.metric("ROC-AUC", f"{best_metrics['roc_auc'] * 100:.2f}%")

        p1, p2 = st.columns(2)
        if CM_PLOT_PATH.exists():
            p1.image(str(CM_PLOT_PATH), caption="Confusion Matrix", use_container_width=True)
        if FI_PLOT_PATH.exists():
            p2.image(str(FI_PLOT_PATH), caption="Feature Importance", use_container_width=True)
