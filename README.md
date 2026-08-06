# Phishing Website Detection using Machine Learning

Classifies a URL as **Legitimate** or **Phishing** using lexical/structural
URL features, Decision Tree and Naive Bayes classifiers, and a Flask web
app for real-time predictions.

## Tech Stack
Python · Scikit-learn · Pandas · NumPy · Matplotlib · Flask

## How it works

1. **`feature_extraction.py`** — turns a raw URL string into ~20 numeric
   features (length, dot/hyphen/`@` counts, presence of an IP address,
   suspicious keywords like "verify"/"login", known shortener domains,
   suspicious TLDs, subdomain depth, etc.). This module is shared by both
   training and the live app so predictions use exactly the same feature
   logic as training.
2. **`generate_dataset.py`** — builds a labeled dataset of ~2,400 URLs.
   No internet access was available in this environment to pull a public
   dataset (e.g. PhishTank / UCI Phishing Websites), so this script
   programmatically generates realistic legitimate URLs and phishing-style
   URLs using well-documented obfuscation tactics (IP-address hosts, `@`
   tricks, brand-name subdomains on suspicious TLDs, URL shorteners,
   long hyphenated hostnames), then adds ~3% label noise so the classes
   aren't trivially separable. **To use a real dataset instead**, replace
   `data/urls_labeled.csv` with a CSV containing `url,label` columns
   (label values `Legitimate`/`Phishing`) — the rest of the pipeline is
   unchanged.
3. **`train_model.py`** — loads the dataset, extracts features, runs EDA
   (class balance, feature distributions, correlation heatmap — saved to
   `plots/`), trains a `DecisionTreeClassifier` and `GaussianNB`, evaluates
   both with accuracy/precision/recall/F1 + confusion matrices, and
   pickles the trained models to `models/`.
4. **`app.py`** — Flask app. Enter a URL, pick a model, get a real-time
   prediction with confidence and the full extracted feature readout.
   Also exposes a JSON endpoint at `/api/predict`.

## Results (on the generated dataset, 80/20 split)

| Model         | Accuracy | Precision | Recall | F1-score |
|---------------|----------|-----------|--------|----------|
| Decision Tree | 0.965    | 0.960     | 0.971  | 0.966    |
| Naive Bayes   | 0.897    | 0.980     | 0.815  | 0.890    |

The Decision Tree outperforms Naive Bayes overall; Naive Bayes is more
conservative (higher precision, lower recall) because its Gaussian
assumption doesn't fit several skewed count-based features well. See
`plots/model_comparison.png`, `plots/feature_importance_decision_tree.png`,
and the confusion matrices in `plots/` for details.

## Setup

```bash
pip install -r requirements.txt

# 1. Generate the training data (skip if you're supplying your own CSV)
python generate_dataset.py

# 2. Train + evaluate both models, save plots and pickled models
python train_model.py

# 3. Run the web app
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

## Project structure

```
phishing-detector/
├── app.py                  # Flask app
├── feature_extraction.py   # shared URL -> feature-vector logic
├── generate_dataset.py     # synthetic dataset generator
├── train_model.py          # EDA + training + evaluation
├── requirements.txt
├── data/
│   └── urls_labeled.csv
├── models/                 # trained models (generated)
├── plots/                  # EDA + evaluation charts (generated)
└── templates/
    └── index.html          # web UI
```

## API usage

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"url": "http://paypal-secure-login.tk/verify", "model": "Decision Tree"}'
```

```json
{
  "url": "http://paypal-secure-login.tk/verify",
  "model": "Decision Tree",
  "prediction": "Phishing",
  "probabilities": {"Legitimate": 0.02, "Phishing": 0.98}
}
```

## Limitations & possible extensions

- Features are **URL-only** (no live page content, WHOIS/domain-age, or
  SSL-certificate checks), so it can miss phishing pages hosted on
  otherwise-clean-looking domains. Adding page-content or domain-age
  features would improve real-world accuracy.
- The training data is synthetically generated rather than pulled from a
  live phishing feed; swapping in a real labeled dataset (PhishTank, UCI
  Phishing Websites, etc.) is a drop-in change to `data/urls_labeled.csv`.
- Could add: Random Forest / Gradient Boosting comparison, ROC/AUC curves,
  a browser extension front-end, periodic retraining on fresh feeds.
