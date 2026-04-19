from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

from flask import Flask, render_template, request

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from legal_clause_matcher.infer import InferenceEngine


app = Flask(__name__)


@lru_cache(maxsize=1)
def get_engine() -> InferenceEngine:
    return InferenceEngine(PROJECT_ROOT)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/section-match", methods=["POST"])
def section_match():
    clause_text = request.form.get("clause_text", "").strip()
    top_k_raw = request.form.get("top_k", "3").strip()

    try:
        top_k = max(1, min(10, int(top_k_raw)))
    except ValueError:
        top_k = 3

    if not clause_text:
        return render_template(
            "index.html",
            section_error="Please provide clause text for section matching.",
        )

    try:
        predictions = get_engine().match_section(clause_text, top_k=top_k)
    except FileNotFoundError:
        return render_template(
            "index.html",
            section_error="Model artifacts not found. Run: python scripts/train_models.py",
            clause_text=clause_text,
            top_k=top_k,
        )

    return render_template(
        "index.html",
        clause_text=clause_text,
        top_k=top_k,
        section_predictions=predictions,
    )


@app.route("/similarity", methods=["POST"])
def similarity():
    clause_a = request.form.get("clause_a", "").strip()
    clause_b = request.form.get("clause_b", "").strip()
    threshold_raw = request.form.get("threshold", "0.5").strip()

    try:
        threshold = float(threshold_raw)
    except ValueError:
        threshold = 0.5

    threshold = max(0.0, min(1.0, threshold))

    if not clause_a or not clause_b:
        return render_template(
            "index.html",
            similarity_error="Please provide both clauses for similarity detection.",
            clause_a=clause_a,
            clause_b=clause_b,
            threshold=threshold,
        )

    try:
        probability = get_engine().similarity_probability(clause_a, clause_b)
    except FileNotFoundError:
        return render_template(
            "index.html",
            similarity_error="Model artifacts not found. Run: python scripts/train_models.py",
            clause_a=clause_a,
            clause_b=clause_b,
            threshold=threshold,
        )

    decision = probability >= threshold

    return render_template(
        "index.html",
        clause_a=clause_a,
        clause_b=clause_b,
        threshold=threshold,
        similarity_probability=probability,
        similarity_decision=decision,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
