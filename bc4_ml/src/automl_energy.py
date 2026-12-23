"""AutoML pipeline for energy consumption regression.

Runs PyCaret and FLAML for energy regression.
Saves all metrics via tracking.py.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    explained_variance_score, max_error, median_absolute_error,
)

from config import AUTOML_TIME_BUDGET, CV_FOLDS, RANDOM_STATE, MODELS_DIR
from data_loader import get_energy_split
from tracking import record_metrics, update_registry
import joblib

warnings.filterwarnings("ignore")


def _regression_metrics(y_true, y_pred):
    """Compute comprehensive regression metrics."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    ev = explained_variance_score(y_true, y_pred)
    me = max_error(y_true, y_pred)
    med_ae = median_absolute_error(y_true, y_pred)

    y_true_arr = np.array(y_true)
    mape = np.mean(np.abs((y_true_arr[y_true_arr != 0] - np.array(y_pred)[y_true_arr != 0])
                          / y_true_arr[y_true_arr != 0])) * 100 if np.any(y_true_arr != 0) else None

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "explained_variance": round(ev, 4),
        "max_error": round(me, 4),
        "median_ae": round(med_ae, 4),
        "mape": round(mape, 2) if mape is not None else None,
    }


def run_pycaret_energy(X_train, y_train, X_test, y_test):
    """Run PyCaret regression and return best model + metrics."""
    from pycaret.regression import RegressionExperiment

    print("\n  PyCaret regression...")
    train_df = X_train.copy()
    train_df["target"] = y_train.values
    test_df = X_test.copy()
    test_df["target"] = y_test.values

    exp = RegressionExperiment()
    exp.setup(train_df, target="target", session_id=RANDOM_STATE,
              fold=CV_FOLDS, verbose=False, html=False)

    best = exp.compare_models(n_select=3, verbose=False)
    best_model = best[0]
    model_name = type(best_model).__name__

    predictions = exp.predict_model(best_model, data=test_df, verbose=False)
    y_pred = predictions["prediction_label"].values

    metrics = _regression_metrics(y_test.values, y_pred)
    print(f"    Best: {model_name} -- RMSE={metrics['rmse']}, R2={metrics['r2']}")

    model_path = MODELS_DIR / f"pycaret_energy_{model_name}.joblib"
    joblib.dump(best_model, model_path)

    record_metrics("energy", "energy", f"pycaret_{model_name}", metrics)
    update_registry("energy", "energy", f"pycaret_{model_name}",
                    model_name, str(model_path), metrics)
    return best_model, metrics


def run_flaml_energy(X_train, y_train, X_test, y_test):
    """Run FLAML AutoML regression and return best model + metrics."""
    from flaml.automl import AutoML

    print("\n  FLAML regression...")
    automl = AutoML()
    automl.fit(X_train, y_train, task="regression",
               time_budget=AUTOML_TIME_BUDGET, verbose=0,
               seed=RANDOM_STATE)

    y_pred = automl.predict(X_test)
    metrics = _regression_metrics(y_test.values, y_pred)
    model_name = automl.best_estimator
    print(f"    Best: {model_name} -- RMSE={metrics['rmse']}, R2={metrics['r2']}")

    model_path = MODELS_DIR / f"flaml_energy_{model_name}.joblib"
    joblib.dump(automl, model_path)

    record_metrics("energy", "energy", f"flaml_{model_name}", metrics)
    update_registry("energy", "energy", f"flaml_{model_name}",
                    model_name, str(model_path), metrics,
                    hyperparams=automl.best_config if hasattr(automl, "best_config") else None)
    return automl, metrics


def run_energy_automl():
    """Run complete energy AutoML pipeline."""
    print("=" * 60)
    print("Energy Consumption Regression -- AutoML")
    print("=" * 60)

    X_train, X_test, y_train, y_test = get_energy_split()
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    try:
        run_flaml_energy(X_train, y_train, X_test, y_test)
    except Exception as e:
        print(f"  FLAML failed: {e}")

    print("\n" + "=" * 60)
    print("Energy AutoML complete!")
    print("=" * 60)


if __name__ == "__main__":
    run_energy_automl()
