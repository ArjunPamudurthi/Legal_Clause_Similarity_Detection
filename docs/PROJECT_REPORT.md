# Project Report: Legal Clause Similarity Detection and Contract Section Matching

## 1. Abstract
This project develops a dual-task legal NLP system using TF-IDF and machine learning for (i) clause similarity detection and (ii) contract section matching. The pipeline demonstrates reproducible preprocessing, feature engineering, model training, and evaluation suitable for academic submission.

## 2. Problem Statement
Manual legal document review is time-consuming and inconsistent. Automated clause-level intelligence can accelerate review by identifying semantically similar clauses and mapping clauses to standard legal sections.

## 3. Objectives
- Build section classifier for legal clauses.
- Build binary clause similarity detector.
- Evaluate with standard metrics and error-focused analysis.

## 4. Dataset Description
- Contract section dataset: labeled legal clauses across key section types.
- Clause pair dataset: pairwise clauses with binary similarity labels.

## 5. Methodology
- Cleaning and normalization of legal text.
- TF-IDF feature extraction for sparse lexical semantics.
- Logistic Regression for multiclass section classification.
- Random Forest with lexical + cosine features for clause similarity.

## 6. Experimental Setup
- Stratified train-test split where applicable.
- Metrics: Accuracy, Macro F1, Precision, Recall, confusion matrix.
- Reproducibility: fixed random seeds.

## 7. Results
Run:
```bash
python scripts/train_models.py
python scripts/evaluate.py
```
Populate this section using generated `artifacts/metrics.json` and `outputs/section_confusion_matrix.png`.

## 8. Conclusion
The project shows that traditional TF-IDF and lightweight ML offer a strong baseline for legal-text understanding and can be expanded with transformer-based models in future work.

## 9. References
- Manning, Raghavan, Schutze. Introduction to Information Retrieval.
- Jurafsky and Martin. Speech and Language Processing.
- scikit-learn documentation.
