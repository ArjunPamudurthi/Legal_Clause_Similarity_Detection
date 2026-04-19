from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocess import normalize_text


def _token_set(text: str) -> set:
    return set(normalize_text(text).split())


def jaccard_similarity(a: str, b: str) -> float:
    sa, sb = _token_set(a), _token_set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa.intersection(sb)) / max(len(sa.union(sb)), 1)


def length_ratio(a: str, b: str) -> float:
    la, lb = len(normalize_text(a).split()), len(normalize_text(b).split())
    if max(la, lb) == 0:
        return 1.0
    return min(la, lb) / max(la, lb)


def lexical_overlap(a: str, b: str) -> float:
    ta = normalize_text(a).split()
    tb = normalize_text(b).split()
    if not ta or not tb:
        return 0.0
    ca, cb = Counter(ta), Counter(tb)
    common = sum((ca & cb).values())
    return common / max(min(len(ta), len(tb)), 1)


def tfidf_pair_cosine(a: str, b: str, vectorizer: TfidfVectorizer | None = None) -> float:
    texts = [normalize_text(a), normalize_text(b)]
    if vectorizer is None:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        matrix = vectorizer.fit_transform(texts)
    else:
        matrix = vectorizer.transform(texts)
    return float(cosine_similarity(matrix[0], matrix[1])[0, 0])


def build_pair_feature_matrix(df, vectorizer: TfidfVectorizer) -> np.ndarray:
    rows = []
    for _, row in df.iterrows():
        a = row["clause_text_a"]
        b = row["clause_text_b"]
        rows.append(
            [
                jaccard_similarity(a, b),
                length_ratio(a, b),
                lexical_overlap(a, b),
                tfidf_pair_cosine(a, b, vectorizer),
            ]
        )
    return np.asarray(rows, dtype=float)
