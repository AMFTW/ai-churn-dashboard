"""Train and evaluate the churn model.

Outputs:
    model/model.joblib     fitted random forest (~0.6 MB)
    model/columns.joblib   feature columns after one-hot encoding
    results/metrics.json   test-set and cross-validation scores, plus a sanity check
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
DATA = Path("data/customer_churn_dataset-training-master.csv")


def load_features(path: Path):
    df = pd.read_csv(path).dropna().drop(columns="CustomerID")
    X = pd.get_dummies(df.drop(columns="Churn")).astype(float)
    y = df["Churn"].astype(int)
    return X, y


def main() -> None:
    X, y = load_features(DATA)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    # Deliberately small forest: same accuracy as the default, ~80x smaller file,
    # so it loads fast on Streamlit Cloud.
    model = RandomForestClassifier(
        n_estimators=100, max_depth=10, min_samples_leaf=50,
        random_state=SEED, n_jobs=-1,
    ).fit(X_train, y_train)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    cv = cross_val_score(
        model, X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        scoring="roc_auc", n_jobs=-1,
    )

    # Sanity check: if a 3-question decision tree scores almost as well as the
    # forest, the labels follow simple rules and high accuracy says little about
    # real-world churn.
    stump3 = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(X_train, y_train)
    linear = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X_train, y_train)

    metrics = {
        "n_customers": int(len(X)),
        "churn_rate": round(float(y.mean()), 3),
        "test_accuracy": round(accuracy_score(y_test, pred), 4),
        "test_precision": round(precision_score(y_test, pred), 4),
        "test_recall": round(recall_score(y_test, pred), 4),
        "test_f1": round(f1_score(y_test, pred), 4),
        "test_roc_auc": round(roc_auc_score(y_test, proba), 4),
        "cv_roc_auc_mean": round(float(cv.mean()), 4),
        "depth3_tree_accuracy": round(stump3.score(X_test, y_test), 4),
        "logistic_regression_accuracy": round(linear.score(X_test, y_test), 4),
        "top_features": pd.Series(model.feature_importances_, X.columns)
            .sort_values(ascending=False).head(6).round(3).to_dict(),
    }

    Path("model").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    joblib.dump(model, "model/model.joblib", compress=3)
    joblib.dump(list(X.columns), "model/columns.joblib")
    Path("results/metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
