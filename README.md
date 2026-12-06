# Credit Risk Modeling: Loan Default Prediction

**Live app:** https://credit-risk-nhimpine.streamlit.app/

An end-to-end machine learning system that estimates the probability that a credit-card client will default next month, with explainable predictions and an interactive **Streamlit** dashboard.

> Built during my Data Science internship at Codec Technologies.

## What it does

| Streamlit page | Functionality |
|---|---|
| **Executive Dashboard** | Applications scored, predicted defaults, risk distribution, model comparison |
| **Applicant Assessment** | Enter an applicant's details and get a default probability, risk tier and the main contributing factors |
| **Risk Analysis** | Low / medium / high-risk distribution, actual default rate per tier, risk by age and credit limit, calibration |
| **Explainability** | Global SHAP importance and per-applicant explanations |
| **Batch Prediction** | Upload a CSV of applicants, download predictions |

## Pipeline

```
UCI dataset -> cleaning -> feature engineering -> encode/scale -> [SMOTE] -> model
                                                                              |
        Streamlit app  <-  Joblib artifact (pipeline + calibrator)  <-  compare, select, calibrate
```

1. **Data:** [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients): 30,000 clients, 23 features, about 22% default.
2. **Cleaning:** undocumented codes in `EDUCATION` and `MARRIAGE` merged into "other"; schema validation shared by training and the app.
3. **Feature engineering** (`src/feature_engineering.py`): credit utilization (average and latest), average repayment amount, payment-delay frequency / worst delay / average delay, outstanding-balance trend, payment-to-bill ratio.
4. **Models compared:** Logistic Regression, Logistic Regression + SMOTE, Decision Tree, Random Forest, XGBoost, LightGBM.
5. **Evaluation:** ROC-AUC, PR-AUC, precision, recall, F1, confusion matrix, calibration curve.
6. **Explainability:** SHAP (`TreeExplainer` / `LinearExplainer`).
7. **Deployment:** the best model is saved with Joblib and loaded by Streamlit.

### Design decisions

- **Leak-free evaluation.** Stratified 70 / 15 / 15 train / validation / test split. The model is selected and the decision threshold tuned on validation data; the test set is used once for reporting.
- **Calibrated probabilities.** Class weights and SMOTE inflate raw scores, so the selected model is wrapped with an isotonic calibrator fitted on validation data. The app therefore shows realistic default probabilities, not just rankings.
- **One pipeline, one artifact.** Feature engineering and preprocessing live inside the saved pipeline, so Streamlit receives raw applicant data and applies exactly the same transformations as training.
- **Honest explanations.** A plain-English reason (e.g. "High credit utilization") is only shown when the applicant's actual value supports it.
- **SMOTE** is used for one variant only and applied only while fitting, never to validation/test data.

## Screenshots

![Dashboard](images/dashboard.png)
![Assessment](images/assessment.png)
![SHAP](images/shap.png)

## Results

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| XGBoost | 0.7813 | 0.5657 | 0.5021 | 0.5934 | 0.5439 |
| Random Forest | 0.7803 | 0.5549 | 0.5360 | 0.5532 | 0.5445 |
| LightGBM | 0.7754 | 0.5632 | 0.5133 | 0.5622 | 0.5367 |
| Decision Tree | 0.7661 | 0.5297 | 0.5076 | 0.5673 | 0.5358 |
| Logistic Regression | 0.7551 | 0.4952 | 0.4724 | 0.5753 | 0.5188 |
| Logistic Regression + SMOTE | 0.7537 | 0.4961 | 0.4713 | 0.5773 | 0.5190 |

*Table: each model on the test set before calibration. The final calibrated XGBoost used in the app: ROC-AUC 0.780, PR-AUC 0.549, precision 0.506, recall 0.587, F1 0.543.*

![ROC and PR curves](reports/roc_pr_curves.png)
![Confusion matrix and calibration](reports/confusion_calibration.png)

Key takeaways:
- XGBoost was selected by validation ROC-AUC. On the test set, the calibrated model reached ROC-AUC 0.780 and PR-AUC 0.549, against a 0.22 default-rate baseline.
- At the chosen threshold it catches 58.7% of defaulters, and 50.6% of its flags are real defaults.
- SMOTE gave no gain over class weighting (ROC-AUC 0.754 vs 0.755).
- The simple, explainable Logistic Regression is only about 0.025 ROC-AUC behind the best model.

## Run it

```bash
cd "Internship Projects/credit-risk-modeling"
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 1. put the UCI file (.xls / .xlsx / .csv) in data/raw/
python -m src.train                 # trains, evaluates, saves models/ and reports/

# 2. launch the app
streamlit run app.py
```

Use `python -m src.train --demo` for a quick run on synthetic data (the app shows a warning banner when the model was trained on demo data). After retraining, the running app picks up the new model automatically on the next interaction.

Batch file format: the UCI columns (`LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE, PAY_1…PAY_6, BILL_AMT1…6, PAY_AMT1…6`); `PAY_0` is accepted as `PAY_1` and an optional `ID` column is kept. The app offers a sample file to download.

## Deploy (Streamlit Community Cloud)

1. Push this folder to GitHub (`models/` and `reports/` are committed; `data/raw/` is git-ignored).
2. On [share.streamlit.io](https://share.streamlit.io) choose the repo and set the main file to `app.py`.
3. To avoid scikit-learn version mismatches when loading the saved model, pin the versions you trained with: run `pip freeze | grep -iE "scikit-learn|imbalanced|xgboost|lightgbm|shap|pandas|numpy"` and copy those pins into `requirements.txt`.

## Project structure

```
credit-risk-modeling/
├── app.py                  # Streamlit application
├── requirements.txt        # pinned library versions
├── README.md
├── .gitignore
├── images/                 # app screenshots used in this README
├── data/
│   ├── raw/                # UCI dataset goes here (git-ignored)
│   └── processed/          # optional cleaned data (git-ignored)
├── models/
│   └── best_model.joblib   # trained, calibrated model used by the app
├── reports/                # metrics, curves, scored test set, plots
└── src/
    ├── config.py           # paths and settings
    ├── data_processing.py  # loading, cleaning, validation, splitting
    ├── feature_engineering.py
    ├── models.py           # pipelines, model zoo, calibrated model
    ├── train.py            # training, comparison, selection, saving
    ├── evaluate.py         # metrics, curves, plots
    ├── explain.py          # SHAP helpers
    ├── predict.py          # load model, score data
    └── make_demo_data.py   # synthetic data for test runs only
```

## Limitations and next steps

- Single snapshot of Taiwanese clients from 2005: no time dimension, so no out-of-time validation or drift monitoring.
- `SEX`, `AGE` and `MARRIAGE` are protected-type attributes in many jurisdictions. They are kept here because they are part of the benchmark dataset; a production credit model would need a fairness and legal review.
- Next: hyper-parameter search (Optuna), monotonic constraints, scorecard conversion, cost-sensitive thresholds, fairness analysis.

## Tech stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, LightGBM, SHAP, Plotly, Streamlit, Joblib.
