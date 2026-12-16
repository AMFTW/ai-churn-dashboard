# Customer Churn Prediction Dashboard

Predicts whether a subscription customer will churn and explains each prediction with SHAP, in a Streamlit dashboard.

**Live demo:** [ai-churn-dashboard.streamlit.app](https://ai-churn-dashboard-y927gexmccpwtu7c4ghruy.streamlit.app)

![App screenshot](screenshot.png)

## Results

Random forest trained on 440,832 customers (stratified 80/20 split, seed 42):

| Metric (held-out test set, 88,167 customers) | Score |
|---|---|
| Accuracy | 99.0% |
| Precision | 99.9% |
| Recall | 98.3% |
| ROC-AUC | 0.9998 (5-fold CV: 0.9998) |

The strongest drivers are support calls, total spend, age, payment delay and a monthly contract.

## Why these scores are so high, and what that means

Real-world churn models usually score far lower, so I checked whether the dataset is unusually easy. It is. The labels follow simple threshold rules:

| Rule in the data | Churn rate |
|---|---|
| More than 5 support calls | 100% |
| Payment delay over 20 days | 100% |
| Total spend under $400 | 100% |
| Monthly contract | 100% |
| Age over 50 (among the rest) | 100% |
| Everyone else | 9% |

A decision tree that asks just 3 questions scores 92.2%, and plain logistic regression scores 89.3%. The high accuracy comes from the synthetic data, not from the model. So I treat this project as a demo of the pipeline, deployment and explainability, not as evidence of predictive skill. Real customer data would score far lower and would need class-imbalance handling, time-based splits and calibration.

`train.py` prints these sanity checks alongside the main metrics. The results are in [`results/metrics.json`](results/metrics.json).

## Fixes in this version

- **Contract options didn't match the data.** The app offered "Yearly", which doesn't exist in the dataset (it has Monthly, Quarterly and Annual). Annual customers were silently encoded as having no contract at all.
- **Inputs outside the training range.** The tenure, usage, payment delay and age sliders went beyond the data's ranges, and "Last Interaction" was missing and always sent as 0. The inputs now match the training data.
- **No evaluation.** Training now uses a seeded stratified split and reports accuracy, precision, recall, ROC-AUC and cross-validation.
- **Repository size.** The model was a 49 MB pickle and the 23 MB dataset was committed. A smaller forest gives the same accuracy in a 0.6 MB file, and the data is now downloaded rather than stored in git.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Retrain

1. Download `customer_churn_dataset-training-master.csv` from the [Customer Churn Dataset](https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset) on Kaggle into `data/`.
2. Run `python train.py`. This writes `model/model.joblib`, `model/columns.joblib` and `results/metrics.json`.

## Tech stack

Python, pandas, scikit-learn (random forest), SHAP, Streamlit, Matplotlib.

Author: Aryaman Melwani
