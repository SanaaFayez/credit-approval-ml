"""Reproducible learning benchmark using the anonymized UCI Credit Approval dataset."""
from pathlib import Path
import json
import hashlib

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "crx.data"
OUTPUT = ROOT / "artifacts"
SEED = 42
NUMERIC = ["A2", "A3", "A8", "A11", "A14", "A15"]
CATEGORICAL = ["A1", "A4", "A5", "A6", "A7", "A9", "A10", "A12", "A13"]
FEATURES = [f"A{i}" for i in range(1, 16)]


def load_data():
    frame = pd.read_csv(DATA, header=None, names=FEATURES + ["label"], na_values="?")
    if frame.shape != (690, 16) or set(frame.label) != {"+", "-"}:
        raise ValueError("Unexpected dataset shape or labels.")
    return frame[FEATURES], frame.label.map({"-": 0, "+": 1})


def build_pipeline(classifier):
    return Pipeline([
        ("preprocessing", ColumnTransformer([
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), NUMERIC),
            ("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore")),
            ]), CATEGORICAL),
        ])),
        ("classifier", classifier)
    ])


def evaluate(model, x, y):
    pred = model.predict(x)
    score = model.predict_proba(x)[:, 1]
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_positive": float(precision_score(y, pred, zero_division=0)),
        "recall_positive": float(recall_score(y, pred, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, score)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()
    }


def main():
    X, y = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=.20, random_state=SEED, stratify=y)
    assert set(x_train.index).isdisjoint(x_test.index)
    candidates = {
        "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                                  random_state=SEED, n_jobs=1),
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    report = {
        "source": "UCI Credit Approval (Quinlan, 1987)",
        "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "seed": SEED, "rows": len(X), "train_rows": len(x_train), "test_rows": len(x_test),
        "missing_cells": int(X.isna().sum().sum()),
        "class_counts": {"-": int((y == 0).sum()), "+": int((y == 1).sum())},
        "train_class_counts": {"-": int((y_train == 0).sum()), "+": int((y_train == 1).sum())},
        "test_class_counts": {"-": int((y_test == 0).sum()), "+": int((y_test == 1).sum())},
        "models": {}
    }
    # All preprocessing is fitted anew inside each fold, on training folds only.
    for name, classifier in candidates.items():
        pipeline = build_pipeline(classifier)
        scores = cross_validate(pipeline, x_train, y_train, cv=folds,
                                scoring=["balanced_accuracy", "roc_auc", "f1_macro"])
        report["models"][name] = {
            "cv_balanced_accuracy_mean": float(np.mean(scores["test_balanced_accuracy"])),
            "cv_balanced_accuracy_std": float(np.std(scores["test_balanced_accuracy"])),
            "cv_roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
            "cv_macro_f1_mean": float(np.mean(scores["test_f1_macro"])),
        }
    # Select using cross-validation only. The holdout never affects model selection.
    chosen = max(candidates, key=lambda n: report["models"][n]["cv_balanced_accuracy_mean"])
    report["selected_model"] = chosen
    fitted = build_pipeline(candidates[chosen]).fit(x_train, y_train)
    baseline = build_pipeline(DummyClassifier(strategy="most_frequent")).fit(x_train, y_train)
    report["holdout_selected"] = evaluate(fitted, x_test, y_test)
    report["holdout_baseline"] = evaluate(baseline, x_test, y_test)
    OUTPUT.mkdir(exist_ok=True)
    joblib.dump(fitted, OUTPUT / "model.joblib")
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
