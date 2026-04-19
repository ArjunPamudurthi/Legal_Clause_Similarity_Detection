from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from legal_clause_matcher.infer import InferenceEngine


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect if two legal clauses are similar")
    parser.add_argument("--clause_a", required=True)
    parser.add_argument("--clause_b", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    engine = InferenceEngine(PROJECT_ROOT)
    probability = engine.similarity_probability(args.clause_a, args.clause_b)
    decision = probability >= args.threshold

    print(f"Similarity probability: {probability:.4f}")
    print(f"Threshold: {args.threshold:.2f}")
    print(f"Predicted similar: {decision}")
