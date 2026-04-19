# Legal Clause Similarity Detection and Contract Section Matching

An academic-grade NLP and machine learning project that solves two legal-tech tasks:
1. Clause similarity detection: decide whether two legal clauses are semantically similar.
2. Contract section matching: classify clauses into standard contract sections.

## Project Objectives
- Build reproducible TF-IDF + ML pipelines for legal text understanding.
- Compare models using academic-style metrics and error analysis.
- Provide an end-to-end workflow from raw CSV data to inference scripts and a Flask web UI.

## Repository Structure
```text
legal_clause_similarity_detection/
  data/raw/
    contract_sections.csv
    clause_pairs.csv
  src/legal_clause_matcher/
    preprocess.py
    features.py
    models.py
    train.py
    infer.py
  scripts/
    train_models.py
    evaluate.py
    match_contract_sections.py
    detect_clause_similarity.py
  templates/
    index.html
  static/
    style.css
  app.py                     # Flask frontend
  artifacts/                 # trained models + metrics
  outputs/                   # confusion matrix + logs
  docs/
    PROJECT_REPORT.md
  requirements.txt
  README.md
```

## Methodology
- Text preprocessing: normalization and punctuation cleanup.
- Section matching model:
  - Features: TF-IDF (word uni/bi-grams)
  - Model: Logistic Regression (multiclass)
- Clause similarity model:
  - Features: lexical overlap + TF-IDF cosine similarity
  - Model: Random Forest Classifier

## Dataset Format
### `contract_sections.csv`
- `clause_id`
- `contract_id`
- `section_label` (target class)
- `clause_text`

### `clause_pairs.csv`
- `pair_id`
- `clause_text_a`
- `clause_text_b`
- `is_similar` (0/1)

## Setup
```bash
cd "d:\NRI-MajorProjects 2026 DS\legal_clause_similarity_detection"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Step 1: Train Models (Required Before UI/Inference)
```bash
python scripts/train_models.py
```

Artifacts created in `artifacts/`:
- `section_classifier.joblib`
- `similarity_model.joblib`
- `similarity_vectorizer.joblib`
- `metrics.json`

## Step 2: Evaluate Models
```bash
python scripts/evaluate.py
```

Output:
- `outputs/section_confusion_matrix.png`
- Printed section/similarity reports

## Step 3: Run Flask Frontend
```bash
python app.py
```
Then open:
- `http://127.0.0.1:5000`

Flask UI supports:
- Contract section matching with Top-K predictions
- Clause similarity probability and threshold-based decision

## CLI Inference Examples
### Contract section matching
```bash
python scripts/match_contract_sections.py --input_csv data/raw/contract_sections.csv --top_k 3
```

### Clause similarity detection
```bash
python scripts/detect_clause_similarity.py --clause_a "The receiving party shall keep all information confidential." --clause_b "Confidential information must not be disclosed to third parties."
```

## Sample Test Cases
Use these in the Flask UI for quick validation.

### Section Matching (single clause input)
1. Input: `The receiving party shall not disclose confidential information to any third party.`  
   Expected top label: `confidentiality`
2. Input: `Either party may terminate this agreement if a material breach is not cured within ten days.`  
   Expected top label: `termination`
3. Input: `All undisputed invoices are payable within thirty days of receipt.`  
   Expected top label: `payment`
4. Input: `In no event shall either party be liable for consequential damages.`  
   Expected top label: `liability`
5. Input: `This agreement shall be governed by the laws of the State of Texas.`  
   Expected top label: `governing_law`
6. Input: `Any dispute shall be submitted to mediation before binding arbitration.`  
   Expected top label: `dispute_resolution`

### Clause Similarity (pair input)
1. Clause A: `Confidential information must not be disclosed to outsiders.`  
   Clause B: `The receiving party shall keep all confidential information private.`  
   Expected: `Similar = Yes`
2. Clause A: `Invoices are due within fifteen days.`  
   Clause B: `Payment must be completed within 15 days after invoice date.`  
   Expected: `Similar = Yes`
3. Clause A: `This agreement is governed by New York law.`  
   Clause B: `The client shall pay all fees within thirty days.`  
   Expected: `Similar = No`
4. Clause A: `Disputes shall be resolved by arbitration.`  
   Clause B: `Consultant shall not solicit customer clients for 18 months.`  
   Expected: `Similar = No`

## Academic Extensions (Future Work)
- Compare TF-IDF with legal-transformer embeddings.
- Add Siamese networks for pairwise clause scoring.
- Evaluate on larger public legal corpora.
- Add explainability (SHAP/LIME).

## License
For academic use.
