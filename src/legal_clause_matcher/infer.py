from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from .features import jaccard_similarity, length_ratio, lexical_overlap, tfidf_pair_cosine
from .models import ensure_logreg_compat, section_predict_topk


class InferenceEngine:
    def __init__(self, project_root: Path):
        artifacts = project_root / "artifacts"
        self.section_model = joblib.load(artifacts / "section_classifier.joblib")
        ensure_logreg_compat(self.section_model)
        self.similarity_model = joblib.load(artifacts / "similarity_model.joblib")
        self.vectorizer = joblib.load(artifacts / "similarity_vectorizer.joblib")

    def match_section(self, clause_text: str, top_k: int = 3):
        return section_predict_topk(self.section_model, clause_text, top_k=top_k)

    def similarity_probability(self, clause_a: str, clause_b: str) -> float:
        x = np.array(
            [
                [
                    jaccard_similarity(clause_a, clause_b),
                    length_ratio(clause_a, clause_b),
                    lexical_overlap(clause_a, clause_b),
                    tfidf_pair_cosine(clause_a, clause_b, self.vectorizer),
                ]
            ],
            dtype=float,
        )
        return float(self.similarity_model.predict_proba(x)[0, 1])

    def is_similar(self, clause_a: str, clause_b: str, threshold: float = 0.5) -> bool:
        return self.similarity_probability(clause_a, clause_b) >= threshold
