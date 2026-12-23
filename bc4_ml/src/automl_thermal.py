"""AutoML pipeline for thermal vote classification.

Runs PyCaret and FLAML for both as-is and interpolated approaches.
Saves all metrics via tracking.py.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, log_loss, cohen_kappa_score,
    matthews_corrcoef, confusion_matrix,
)

from config import AUTOML_TIME_BUDGET, CV_FOLDS, RANDOM_STATE, MODELS_DIR
from data_loader import get_thermal_asis_split, get_thermal_interp_split
from tracking import record_metrics, update_registry
import joblib

warnings.filterwarnings("ignore")


def _classification_metrics(y_true, y_pred, y_proba=None):
    """Compute comprehensive classification metrics."""
    metrics = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision_macro": round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "recall_macro": round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "f1_macro": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "f1_weighted": round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, y_pred), 4),
        "cohen_kappa": round(cohen_kappa_score(y_true, y_pred), 4),
        "mcc": round(matthews_corrcoef(y_true, y_pred), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_proba is not None:
        try:
            metrics["log_loss"] = round(log_loss(y_true, y_proba), 4)
        except Exception:
            pass
    return metrics


def run_pycaret_thermal(X_train, y_train, X_test, y_test, approach: str):
    """Run PyCaret classification and return best model + metrics."""
    from pycaret.classification import ClassificationExperiment

    print(f"\n  PyCaret classification ({approach})...")
    train_df = X_train.copy()
    train_df["target"] = y_train.values
    test_df = X_test.copy()
    test_df["target"] = y_test.values

    exp = ClassificationExperiment()
    n_folds = min(CV_FOLDS, y_train.value_counts().min())
    n_folds = max(2, n_folds)
    exp.setup(train_df, target="target", session_id=RANDOM_STATE,
              fold=n_folds, verbose=False, html=False)

    best = exp.compare_models(n_select=3, verbose=False)
    best_model = best[0]
    model_name = type(best_model).__name__

    predictions = exp.predict_model(best_model, data=test_df, verbose=False)
    y_pred = predictions["prediction_label"].values
    try:
        y_proba = exp.predict_model(best_model, data=test_df, raw_score=True, verbose=False)
        proba_cols = [c for c in y_proba.columns if c.startswith("prediction_score_")]
        y_proba_vals = y_proba[proba_cols].values if proba_cols else None
    except Exception:
        y_proba_vals = None

    metrics = _classification_metrics(y_test.values, y_pred, y_proba_vals)
    print(f"    Best: {model_name} -- accuracy={metrics['accuracy']}, F1={metrics['f1_macro']}")

    # Save model
    model_path = MODELS_DIR / f"pycaret_thermal_{approach}_{model_name}.joblib"
    joblib.dump(best_model, model_path)

    record_metrics("thermal", approach, f"pycaret_{model_name}", metrics)
    update_registry("thermal", approach, f"pycaret_{model_name}",
                    model_name, str(model_path), metrics)
    return best_model, metrics


def run_flaml_thermal(X_train, y_train, X_test, y_test, approach: str):
    """Run FLAML AutoML classification and return best model + metrics."""
    from flaml.automl import AutoML

    print(f"\n  FLAML classification ({approach})...")
    automl = AutoML()
    automl.fit(X_train, y_train, task="classification",
               time_budget=AUTOML_TIME_BUDGET, verbose=0,
               seed=RANDOM_STATE)

    y_pred = automl.predict(X_test)
    try:
        y_proba = automl.predict_proba(X_test)
    except Exception:
        y_proba = None

    metrics = _classification_metrics(y_test.values, y_pred, y_proba)
    model_name = automl.best_estimator
    print(f"    Best: {model_name} -- accuracy={metrics['accuracy']}, F1={metrics['f1_macro']}")

    model_path = MODELS_DIR / f"flaml_thermal_{approach}_{model_name}.joblib"
    joblib.dump(automl, model_path)

    record_metrics("thermal", approach, f"flaml_{model_name}", metrics)
    update_registry("thermal", approach, f"flaml_{model_name}",
                    model_name, str(model_path), metrics,
                    hyperparams=automl.best_config if hasattr(automl, "best_config") else None)
    return automl, metrics


def run_thermal_automl():
    """Run complete thermal AutoML pipeline for both approaches."""
    print("=" * 60)
    print("Thermal Classification -- AutoML")
    print("=" * 60)

    # Approach 1: as-is
    print("\n--- Approach 1: As-is (262 rows) ---")
    X_train, X_test, y_train, y_test = get_thermal_asis_split()
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    try:
        run_flaml_thermal(X_train, y_train, X_test, y_test, "asis")
    except Exception as e:
        print(f"  FLAML failed: {e}")

    # Approach 2: interpolated
    print("\n--- Approach 2: Interpolated (~21K rows) ---")
    try:
        X_train, X_test, y_train, y_test = get_thermal_interp_split()
        print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

        try:
            run_flaml_thermal(X_train, y_train, X_test, y_test, "interp")
        except Exception as e:
            print(f"  FLAML failed: {e}")
    except FileNotFoundError:
        print("  Interpolated data not found. Run interpolate_votes.py first.")

    print("\n" + "=" * 60)
    print("Thermal AutoML complete!")
    print("=" * 60)


if __name__ == "__main__":
    run_thermal_automl()
