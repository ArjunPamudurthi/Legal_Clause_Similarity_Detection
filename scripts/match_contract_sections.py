from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from legal_clause_matcher.infer import InferenceEngine


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Match contract clauses to section labels")
    parser.add_argument("--input_csv", required=True, help="CSV with at least a clause_text column")
    parser.add_argument("--top_k", type=int, default=3)
    args = parser.parse_args()

    engine = InferenceEngine(PROJECT_ROOT)
    df = pd.read_csv(args.input_csv)

    if "clause_text" not in df.columns:
        raise ValueError("Input CSV must contain a 'clause_text' column")

    for i, clause in enumerate(df["clause_text"].fillna(""), start=1):
        predictions = engine.match_section(clause, top_k=args.top_k)
        print(f"Clause {i}: {clause[:90]}")
        for label, score in predictions:
            print(f"  - {label}: {score:.4f}")
        print()
