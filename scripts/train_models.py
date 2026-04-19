from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from legal_clause_matcher.train import train_all


if __name__ == "__main__":
    metrics = train_all(PROJECT_ROOT)
    print("Training completed. Metrics summary:")
    print(json.dumps({
        "section_accuracy": metrics["section_classifier"]["accuracy"],
        "section_macro_f1": metrics["section_classifier"]["macro_f1"],
        "similarity_accuracy": metrics["similarity_classifier"]["accuracy"],
        "similarity_macro_f1": metrics["similarity_classifier"]["macro_f1"],
    }, indent=2))
