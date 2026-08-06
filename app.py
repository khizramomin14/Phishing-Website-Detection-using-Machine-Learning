"""
app.py
------
Flask web app: user enters a URL, app extracts features and returns a
real-time Legitimate / Phishing prediction using the trained model.
"""

import pickle
import pandas as pd
from flask import Flask, render_template, request

from feature_extraction import extract_features, FEATURE_NAMES

app = Flask(__name__)

MODELS_DIR = "models"

with open(f"{MODELS_DIR}/decision_tree.pkl", "rb") as f:
    dt_model = pickle.load(f)
with open(f"{MODELS_DIR}/naive_bayes.pkl", "rb") as f:
    nb_model = pickle.load(f)
with open(f"{MODELS_DIR}/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
with open(f"{MODELS_DIR}/feature_names.pkl", "rb") as f:
    feature_names = pickle.load(f)

MODELS = {
    "Decision Tree": dt_model,
    "Naive Bayes": nb_model,
}


def predict_url(url: str, model_name: str):
    feats = extract_features(url)
    X = pd.DataFrame([feats])[feature_names]

    model = MODELS[model_name]
    if model_name == "Naive Bayes":
        X_input = scaler.transform(X)
    else:
        X_input = X

    pred = model.predict(X_input)[0]
    proba = None
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        probs = model.predict_proba(X_input)[0]
        proba = dict(zip(classes, probs))

    return pred, proba, feats


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        url = request.form.get("url", "").strip()
        model_choice = request.form.get("model", "Decision Tree")

        if url:
            pred, proba, feats = predict_url(url, model_choice)
            confidence = None
            if proba:
                confidence = round(proba[pred] * 100, 2)

            result = {
                "url": url,
                "model": model_choice,
                "prediction": pred,
                "confidence": confidence,
                "features": feats,
            }

    return render_template("index.html", result=result)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API endpoint: POST {"url": "...", "model": "Decision Tree"}"""
    data = request.get_json(force=True)
    url = data.get("url", "").strip()
    model_choice = data.get("model", "Decision Tree")

    if not url:
        return {"error": "No URL provided"}, 400
    if model_choice not in MODELS:
        return {"error": f"Unknown model '{model_choice}'"}, 400

    pred, proba, feats = predict_url(url, model_choice)
    response = {
        "url": url,
        "model": model_choice,
        "prediction": pred,
        "probabilities": proba,
    }
    return response


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
