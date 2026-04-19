from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from .models import train_section_classifier, train_similarity_classifier


def train_all(project_root: Path) -> dict:
    data_dir = project_root / "data" / "raw"
    artifacts_dir = project_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    sections = pd.read_csv(data_dir / "contract_sections.csv")
    pairs = pd.read_csv(data_dir / "clause_pairs.csv")

    section_result = train_section_classifier(sections)
    similarity_result = train_similarity_classifier(pairs)

    joblib.dump(section_result.pipeline, artifacts_dir / "section_classifier.joblib")
    joblib.dump(similarity_result.model, artifacts_dir / "similarity_model.joblib")
    joblib.dump(similarity_result.vectorizer, artifacts_dir / "similarity_vectorizer.joblib")

    metrics = {
        "section_classifier": section_result.metrics,
        "similarity_classifier": similarity_result.metrics,
    }

    with open(artifacts_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics
