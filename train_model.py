"""
train_model.py
---------------
End-to-end training pipeline:
1. Load labeled URL dataset
2. Extract features (feature_extraction.py)
3. Exploratory Data Analysis (EDA) with Matplotlib
4. Train/test split
5. Train Decision Tree and Naive Bayes classifiers
6. Evaluate with accuracy, precision, recall, F1-score, confusion matrix
7. Save trained models + plots
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)
from sklearn.preprocessing import StandardScaler
import pickle

from feature_extraction import extract_features, FEATURE_NAMES

DATA_PATH = "data/urls_labeled.csv"
PLOTS_DIR = "plots"
MODELS_DIR = "models"


def load_and_featurize(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path)
    print(f"Loaded {len(raw)} rows.")

    feature_rows = [extract_features(u) for u in raw["url"]]
    features_df = pd.DataFrame(feature_rows)
    features_df["label"] = raw["label"].values
    features_df["url"] = raw["url"].values
    return features_df


def run_eda(df: pd.DataFrame):
    print("\n--- EDA ---")
    print(df["label"].value_counts())
    print("\nMissing values per column:\n", df.isnull().sum().sum(), "total nulls")
    print("\nFeature summarystats:\n", df[FEATURE_NAMES].describe().T[["mean", "std", "min", "max"]])

    # 1. Class balance bar chart
    plt.figure(figsize=(5, 4))
    df["label"].value_counts().plot(kind="bar", color=["#2ecc71", "#e74c3c"])
    plt.title("Class Distribution")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/class_distribution.png", dpi=150)
    plt.close()

    # 2. Feature distributions for a few key discriminative features
    key_features = ["url_length", "count_dots", "suspicious_word_count",
                     "has_ip", "count_hyphens", "subdomain_count"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, feat in zip(axes.flatten(), key_features):
        for label, color in [("Legitimate", "#2ecc71"), ("Phishing", "#e74c3c")]:
            subset = df[df["label"] == label][feat]
            ax.hist(subset, bins=20, alpha=0.6, label=label, color=color)
        ax.set_title(feat)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/feature_distributions.png", dpi=150)
    plt.close()

    # 3. Correlation heatmap
    plt.figure(figsize=(12, 10))
    corr = df[FEATURE_NAMES].corr()
    im = plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(len(FEATURE_NAMES)), FEATURE_NAMES, rotation=90, fontsize=7)
    plt.yticks(range(len(FEATURE_NAMES)), FEATURE_NAMES, fontsize=7)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/correlation_heatmap.png", dpi=150)
    plt.close()

    print(f"\nEDA plots saved to {PLOTS_DIR}/")


def evaluate_model(name, model, X_test, y_test, plots_dir=PLOTS_DIR):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, pos_label="Phishing")
    rec = recall_score(y_test, preds, pos_label="Phishing")
    f1 = f1_score(y_test, preds, pos_label="Phishing")

    print(f"\n=== {name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(classification_report(y_test, preds))

    cm = confusion_matrix(y_test, preds, labels=["Legitimate", "Phishing"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                   display_labels=["Legitimate", "Phishing"])
    fig, ax = plt.subplots(figsize=(5, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    safe_name = name.lower().replace(" ", "_")
    plt.savefig(f"{plots_dir}/confusion_matrix_{safe_name}.png", dpi=150)
    plt.close()

    return {"model": name, "accuracy": acc, "precision": prec,
            "recall": rec, "f1_score": f1}


def main():
    df = load_and_featurize(DATA_PATH)
    run_eda(df)

    X = df[FEATURE_NAMES]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain size: {len(X_train)}  Test size: {len(X_test)}")

    # Scale features (helps Naive Bayes / keeps pipeline consistent)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = []

    # --- Decision Tree ---
    dt = DecisionTreeClassifier(max_depth=8, random_state=42, class_weight="balanced")
    dt.fit(X_train, y_train)  # trees don't need scaling
    results.append(evaluate_model("Decision Tree", dt, X_test, y_test))

    # Feature importance plot
    importances = pd.Series(dt.feature_importances_, index=FEATURE_NAMES).sort_values()
    plt.figure(figsize=(8, 8))
    importances.plot(kind="barh", color="#3498db")
    plt.title("Decision Tree - Feature Importance")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/feature_importance_decision_tree.png", dpi=150)
    plt.close()

    # Visualize a shallow version of the tree for readability
    plt.figure(figsize=(20, 10))
    plot_tree(dt, max_depth=3, feature_names=FEATURE_NAMES,
              class_names=dt.classes_, filled=True, fontsize=8)
    plt.title("Decision Tree (top 3 levels)")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/decision_tree_visual.png", dpi=150)
    plt.close()

    # --- Naive Bayes ---
    nb = GaussianNB()
    nb.fit(X_train_scaled, y_train)
    results.append(evaluate_model("Naive Bayes", nb, X_test_scaled, y_test))

    # --- Model comparison chart ---
    results_df = pd.DataFrame(results).set_index("model")
    ax = results_df.plot(kind="bar", figsize=(8, 5), ylim=(0, 1))
    plt.title("Model Comparison")
    plt.ylabel("Score")
    plt.xticks(rotation=0)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/model_comparison.png", dpi=150)
    plt.close()

    print("\n--- Final comparison ---")
    print(results_df)

    # --- Persist best-performing model + scaler + feature list ---
    best_row = results_df["accuracy"].idxmax()
    print(f"\nBest model by accuracy: {best_row}")

    with open(f"{MODELS_DIR}/decision_tree.pkl", "wb") as f:
        pickle.dump(dt, f)
    with open(f"{MODELS_DIR}/naive_bayes.pkl", "wb") as f:
        pickle.dump(nb, f)
    with open(f"{MODELS_DIR}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(f"{MODELS_DIR}/feature_names.pkl", "wb") as f:
        pickle.dump(FEATURE_NAMES, f)
    with open(f"{MODELS_DIR}/best_model_name.pkl", "wb") as f:
        pickle.dump(best_row, f)

    results_df.to_csv(f"{MODELS_DIR}/results_summary.csv")
    print(f"\nModels saved to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
