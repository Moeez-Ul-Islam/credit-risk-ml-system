# Credit Risk ML System

A production-ready credit risk model that predicts whether a borrower will
default on a loan, with explanations and a live demo.

Live demo: https://huggingface.co/spaces/Moeezgorsee56/credit-risk-ml-system

Built as part of my machine learning learning track (Sheryians AI School
project, built step by step with my own code).

## What it does

- Predicts loan default from 11 applicant and loan fields
- Explains each prediction with SHAP
- Serves predictions through a FastAPI `/predict` endpoint

## Dataset

`credit_risk_dataset.csv` — 32,581 loan applications, 12 columns.
Target `loan_status`: 0 = loan repaid (25,473, 78.18%), 1 = default
(7,108, 21.82%). Missing values: `person_emp_length` 895,
`loan_int_rate` 3,116 (filled with the median).

## Results (test set, 20% split, seed 42)

| Model | Accuracy | ROC-AUC | F1 |
| --- | --- | --- | --- |
| Logistic Regression (baseline) | 0.864 | 0.862 | 0.633 |
| Random Forest (100 trees) | 0.929 | 0.927 | 0.813 |
| **XGBoost (100 trees)** | **0.932** | **0.949** | **0.824** |

Honest findings from the build:

- Class weights (`class_weight='balanced'` on Logistic Regression,
  `scale_pos_weight=3.58` on XGBoost) gave **no F1 gain**.
- Threshold tuning (0.2 to 0.7) gave **no gain** either: 0.5 is best,
  F1 0.824.
- SHAP top features: `person_income`, `loan_percent_income`,
  `loan_int_rate`, `person_home_ownership_RENT`.

## API

Run locally:

```bash
pip install -r requirements.txt
uvicorn main:app --port 8000
```

Then open `http://127.0.0.1:8000/docs` for the interactive docs.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"person_age": 22, "person_income": 59000, "person_home_ownership": "RENT", "person_emp_length": 123.0, "loan_intent": "PERSONAL", "loan_grade": "D", "loan_amnt": 35000, "loan_int_rate": 16.02, "loan_percent_income": 0.59, "cb_person_default_on_file": "Y", "cb_person_cred_hist_length": 3}'
```

Example response:

```json
{"default_probability": 0.839, "default_prediction": 1, "threshold": 0.5, "Result": "High Risk"}
```

## Deploy

- **Live demo (free):** https://huggingface.co/spaces/Moeezgorsee56/credit-risk-ml-system — Gradio Space running the same trained model. The free ZeroGPU quota is limited per day, so predictions may pause when it runs out.
- **Render (free tier):** create a Web Service from this repo. `render.yaml` is included, so Render picks up the Docker build automatically. Note: Render asks for a credit card for identity verification even on the free plan.
- **Hugging Face Docker Spaces:** need a PRO subscription ($9/month).

## Stack

Python, XGBoost, scikit-learn, Pandas, SHAP, FastAPI, Docker
