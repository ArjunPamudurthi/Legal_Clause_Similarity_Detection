from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .features import build_pair_feature_matrix
from .preprocess import normalize_text


@dataclass
class SectionModelResult:
    pipeline: Pipeline
    metrics: dict


@dataclass
class SimilarityModelResult:
    model: RandomForestClassifier
    vectorizer: TfidfVectorizer
    metrics: dict


def ensure_logreg_compat(pipeline: Pipeline) -> None:
    """Patch LogisticRegression attributes for cross-version sklearn compatibility."""
    clf = pipeline.named_steps.get("clf")
    if clf is not None and not hasattr(clf, "multi_class"):
        clf.multi_class = "auto"


def train_section_classifier(df, random_state: int = 42) -> SectionModelResult:
    x = df["clause_text"].fillna("").map(normalize_text)
    y = df["section_label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        stratify=y,
        random_state=random_state,
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.98, sublinear_tf=True),
            ),
            (
                "clf",
                LogisticRegression(max_iter=2500, class_weight="balanced"),
            ),
        ]
    )

    pipeline.fit(x_train, y_train)
    ensure_logreg_compat(pipeline)
    preds = pipeline.predict(x_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "macro_f1": float(f1_score(y_test, preds, average="macro")),
        "classification_report": classification_report(y_test, preds, output_dict=True, zero_division=0),
    }
    return SectionModelResult(pipeline=pipeline, metrics=metrics)


def train_similarity_classifier(df, random_state: int = 42) -> SimilarityModelResult:
    x_text = (
        df["clause_text_a"].fillna("").map(normalize_text)
        + " "
        + df["clause_text_b"].fillna("").map(normalize_text)
    )
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.98, sublinear_tf=True)
    vectorizer.fit(x_text)

    x = build_pair_feature_matrix(df, vectorizer)
    y = df["is_similar"].astype(int).values

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        stratify=y,
        random_state=random_state,
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=2,
        random_state=random_state,
        class_weight="balanced_subsample",
    )

    model.fit(x_train, y_train)
    preds = model.predict(x_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "macro_f1": float(f1_score(y_test, preds, average="macro")),
        "classification_report": classification_report(y_test, preds, output_dict=True, zero_division=0),
        "feature_importances": {
            "jaccard": float(model.feature_importances_[0]),
            "length_ratio": float(model.feature_importances_[1]),
            "lexical_overlap": float(model.feature_importances_[2]),
            "tfidf_cosine": float(model.feature_importances_[3]),
        },
    }
    return SimilarityModelResult(model=model, vectorizer=vectorizer, metrics=metrics)


def section_predict_topk(pipeline: Pipeline, clause_text: str, top_k: int = 3):
    ensure_logreg_compat(pipeline)
    cleaned = normalize_text(clause_text)
    proba = pipeline.predict_proba([cleaned])[0]
    classes = pipeline.classes_
    indices = np.argsort(proba)[::-1][:top_k]
    return [(str(classes[i]), float(proba[i])) for i in indices]
