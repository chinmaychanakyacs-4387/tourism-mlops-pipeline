"""
Stage 3 - Model Building with Experimentation Tracking
------------------------------------------------------
Loads the train/test splits produced by prep.py (in GitHub Actions these
arrive as a workflow artifact), tunes two candidate models with
cross-validated grid search, logs every parameter combination and score to
MLflow, evaluates on the held-out test set, and saves the best model to
model/best_model.joblib so the pipeline can commit it to the repository.
"""
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("model")
TARGET = "ProdTaken"
RANDOM_STATE = 42

mlflow.set_tracking_uri("sqlite:///mlflow.db")  # every run is stored in this one local file
mlflow.set_experiment("tourism-wellness-package")


def load_splits():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    return (train.drop(columns=[TARGET]), train[TARGET],
            test.drop(columns=[TARGET]), test[TARGET])


def build_preprocessor(X):
    """One-hot encode text columns; numeric columns pass through unchanged
    (tree-based models do not need scaling)."""
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_cols = X.select_dtypes(include="number").columns.tolist()
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ])


def candidate_models(y_train):
    """Each candidate: an estimator plus the parameter grid to tune.
    Class imbalance (~19% buyers) is handled with class weights."""
    imbalance_ratio = (y_train == 0).sum() / (y_train == 1).sum()
    return {
        "RandomForest": (
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
            {
                "model__n_estimators": [200, 300],
                "model__max_depth": [10, None],
                "model__min_samples_leaf": [1, 3],
            },
        ),
        "XGBoost": (
            XGBClassifier(scale_pos_weight=imbalance_ratio, eval_metric="logloss",
                          random_state=RANDOM_STATE, n_jobs=-1),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [4, 6],
                "model__learning_rate": [0.05, 0.1],
            },
        ),
    }


def evaluate(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision": round(precision_score(y, pred), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "roc_auc": round(roc_auc_score(y, proba), 4),
    }


def main():
    X_train, y_train, X_test, y_test = load_splits()
    print(f"Train {X_train.shape} | Test {X_test.shape}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []

    for name, (estimator, grid) in candidate_models(y_train).items():
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", estimator)])
        search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1)

        with mlflow.start_run(run_name=name):
            search.fit(X_train, y_train)

            # Log EVERY tuned parameter combination as a nested child run
            cvr = search.cv_results_
            for i, params in enumerate(cvr["params"]):
                with mlflow.start_run(run_name=f"{name}-combo-{i + 1}", nested=True):
                    mlflow.log_params({k.replace("model__", ""): v for k, v in params.items()})
                    mlflow.log_metric("cv_f1_mean", cvr["mean_test_score"][i])
                    mlflow.log_metric("cv_f1_std", cvr["std_test_score"][i])

            # Log the winner of this model family and its test-set performance
            best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
            test_metrics = evaluate(search.best_estimator_, X_test, y_test)
            mlflow.log_params(best_params)
            mlflow.log_metric("best_cv_f1", search.best_score_)
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        print(f"\n{name}: best CV F1 = {search.best_score_:.4f}")
        print(f"  best params : {best_params}")
        print(f"  test metrics: {test_metrics}")
        results.append((name, search, best_params, test_metrics))

    # Choose the best model on cross-validated F1 (the test set stays untouched
    # for selection, so the reported test score is an honest estimate)
    best_name, best_search, best_params, best_metrics = max(results, key=lambda r: r[1].best_score_)
    print(f"\nSELECTED MODEL: {best_name}")
    print(classification_report(y_test, best_search.best_estimator_.predict(X_test),
                                target_names=["Not purchased", "Purchased"]))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_search.best_estimator_, MODEL_DIR / "best_model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps({
        "model": best_name,
        "best_params": best_params,
        "cv_f1": round(best_search.best_score_, 4),
        "test_metrics": best_metrics,
        "features": X_train.columns.tolist(),
    }, indent=2, default=str))
    print(f"Saved best model to {MODEL_DIR / 'best_model.joblib'}")


if __name__ == "__main__":
    main()
