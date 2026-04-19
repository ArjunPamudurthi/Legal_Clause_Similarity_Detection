from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import joblib
from legal_clause_matcher.features import build_pair_feature_matrix
from legal_clause_matcher.preprocess import normalize_text


def evaluate_section_model():
    model = joblib.load(PROJECT_ROOT / "artifacts" / "section_classifier.joblib")
    df = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "contract_sections.csv")

    x = df["clause_text"].fillna("").map(normalize_text)
    y = df["section_label"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )

    y_pred = model.predict(x_test)
    report = classification_report(y_test, y_pred, zero_division=0)
    print("Section Matching Classification Report")
    print(report)

    fig, ax = plt.subplots(figsize=(12, 8))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, xticks_rotation=45, ax=ax)
    plt.tight_layout()
    out_path = PROJECT_ROOT / "outputs" / "section_confusion_matrix.png"
    fig.savefig(out_path)
    print(f"Saved confusion matrix to: {out_path}")


def evaluate_similarity_model():
    model = joblib.load(PROJECT_ROOT / "artifacts" / "similarity_model.joblib")
    vectorizer = joblib.load(PROJECT_ROOT / "artifacts" / "similarity_vectorizer.joblib")
    df = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "clause_pairs.csv")

    x = build_pair_feature_matrix(df, vectorizer)
    y = df["is_similar"].astype(int)
    _, x_test, _, y_test = train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)

    y_pred = model.predict(x_test)
    print("Clause Similarity Classification Report")
    print(classification_report(y_test, y_pred, zero_division=0))


if __name__ == "__main__":
    evaluate_section_model()
    evaluate_similarity_model()

    metrics_file = PROJECT_ROOT / "artifacts" / "metrics.json"
    if metrics_file.exists():
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        print("\nTraining metrics.json snapshot:")
        print(json.dumps(metrics, indent=2)[:1200])
