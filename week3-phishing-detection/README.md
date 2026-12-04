# Week 3: AI-Based Phishing Detection System

A production-ready machine learning security system that analyzes URLs using lexical, structural, and domain-based features to classify them as **Safe** or **Phishing**, complete with evaluation plots and a clean Streamlit web interface.

## Project Structure

```text
week3-phishing-detection/
├── data/
│   ├── generate_dataset.py      # Generates 2,400 balanced URLs (1,200 Safe, 1,200 Phishing)
│   └── phishing_urls.csv        # Labeled URL dataset (`url`, `label`)
├── src/
│   ├── __init__.py
│   ├── feature_extraction.py    # 16 lexical, structural, and domain features
│   ├── train_model.py           # Preprocessing, 80/20 stratified split, model comparison & plots
│   └── predict.py               # Reusable `predict_url(url)` inference & CLI tester
├── models/
│   ├── phishing_model.pkl       # Saved best classifier bundle
│   ├── metrics.json             # Evaluation metrics summary
│   ├── confusion_matrix.png     # Confusion matrix heatmap
│   └── feature_importance.png   # Random Forest feature importance chart
├── app.py                       # Minimalist, trust-focused Streamlit web UI
├── requirements.txt
├── .gitignore
└── README.md
```

## Architecture & Features

1. **Feature Extraction (`src/feature_extraction.py`)**
   Extracts 16 features per URL using `urllib.parse`, `re`, and offline `tldextract`:
   - `url_length`, `hostname_length`, `path_length`
   - `dot_count`, `hyphen_count`, `at_count`, `question_count`, `percent_count`, `equal_count`, `digit_count`, `subdir_count`
   - `has_https`, `has_ip`, `subdomain_count`, `url_entropy`, `suspicious_keyword_count` (`login`, `verify`, `update`, `secure`, `account`, `bank`, `free`, `confirm`)
2. **Model Training & Evaluation (`src/train_model.py`)**
   - Drops nulls/duplicates, validates binary labels (`0 = Legitimate`, `1 = Phishing`), and performs an 80/20 stratified split (`1,920` train / `480` test).
   - Trains and compares **Logistic Regression** and **Random Forest Classifier**, exports `models/phishing_model.pkl`, `models/metrics.json`, `models/confusion_matrix.png`, and `models/feature_importance.png`.
   - Compatible with any Kaggle Phishing URLs CSV containing `url` and `label` columns via `--data <path>`.
3. **Inference (`src/predict.py`) & Web App (`app.py`)**
   - `predict_url(url)` returns verdict (`Safe` / `Phishing`), confidence percentage, extracted features, and human-readable risk indicators.

## Evaluation Metrics Summary

Evaluated on the 20% stratified hold-out test set (480 URLs: 240 Legitimate, 240 Phishing):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## Setup & Run Commands

```powershell
cd week3-phishing-detection

# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate dataset (if data/phishing_urls.csv is missing)
python data/generate_dataset.py

# 4. Train model and generate evaluation plots
python -m src.train_model

# 5. Test inference via CLI
python -m src.predict
python -m src.predict --url "http://paypal.com.secure-verify-login-42.tk/login/confirm"

# 6. Launch Streamlit web interface
streamlit run app.py
```

## Screenshots

<!-- Add your UI & evaluation screenshots below -->
- **Streamlit Web App — Safe URL Verdict:** `<!-- ![Safe Verdict](docs/screenshot_safe.png) -->`
- **Streamlit Web App — Phishing URL Verdict:** `<!-- ![Phishing Verdict](docs/screenshot_phishing.png) -->`
- **Confusion Matrix & Feature Importance:** See [`models/confusion_matrix.png`](./models/confusion_matrix.png) and [`models/feature_importance.png`](./models/feature_importance.png).
