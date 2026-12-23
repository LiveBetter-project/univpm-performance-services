"""Optuna hyperparameter optimization for best ML models.

Takes the best algorithm from AutoML and tunes further with Bayesian optimization.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
import joblib

from config import OPTUNA_TRIALS_HPO, CV_FOLDS, RANDOM_STATE, MODELS_DIR
from tracking import record_metrics, update_registry, save_optuna_trials

warnings.filterwarnings("ignore")


def _get_search_space(trial, task: str):
    """Define Optuna search space based on model type."""
    model_type = trial.suggest_categorical("model_type",
        ["rf", "gb", "extra_trees", "xgboost", "lightgbm", "svm", "knn"])

    params = {}

    if model_type in ("rf", "gb", "extra_trees"):
        params["n_estimators"] = trial.suggest_int("n_estimators", 50, 500)
        params["max_depth"] = trial.suggest_int("max_depth", 3, 20)
        params["min_samples_split"] = trial.suggest_int("min_samples_split", 2, 20)
        params["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 1, 10)
        if model_type in ("rf", "extra_trees"):
            params["max_features"] = trial.suggest_categorical("max_features", ["sqrt", "log2", None])
        else:
            params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)

    elif model_type == "xgboost":
        params["n_estimators"] = trial.suggest_int("n_estimators", 50, 500)
        params["max_depth"] = trial.suggest_int("max_depth", 3, 20)
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
        params["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.6, 1.0)
        params["min_child_weight"] = trial.suggest_int("min_child_weight", 1, 10)
        params["reg_alpha"] = trial.suggest_float("reg_alpha", 0.0, 1.0)
        params["reg_lambda"] = trial.suggest_float("reg_lambda", 0.0, 1.0)

    elif model_type == "lightgbm":
        params["n_estimators"] = trial.suggest_int("n_estimators", 50, 500)
        params["max_depth"] = trial.suggest_int("max_depth", 3, 20)
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        params["num_leaves"] = trial.suggest_int("num_leaves", 15, 127)
        params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
        params["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.6, 1.0)
        params["reg_alpha"] = trial.suggest_float("reg_alpha", 0.0, 1.0)
        params["reg_lambda"] = trial.suggest_float("reg_lambda", 0.0, 1.0)

    elif model_type == "svm":
        params["C"] = trial.suggest_float("C", 0.1, 100.0, log=True)
        params["gamma"] = trial.suggest_categorical("gamma", ["scale", "auto"])
        params["kernel"] = trial.suggest_categorical("kernel", ["rbf", "poly", "sigmoid"])

    elif model_type == "knn":
        params["n_neighbors"] = trial.suggest_int("n_neighbors", 3, 30)
        params["weights"] = trial.suggest_categorical("weights", ["uniform", "distance"])
        params["p"] = trial.suggest_int("p", 1, 2)

    return model_type, params


def _create_model(model_type: str, task: str, params: dict):
    """Create model instance from type + params."""
    if task == "classification":
        if model_type == "rf":
            return RandomForestClassifier(**params, random_state=RANDOM_STATE, n_jobs=-1)
        elif model_type == "gb":
            return GradientBoostingClassifier(**params, random_state=RANDOM_STATE)
        elif model_type == "extra_trees":
            return ExtraTreesClassifier(**params, random_state=RANDOM_STATE, n_jobs=-1)
        elif model_type == "xgboost":
            from xgboost import XGBClassifier
            return XGBClassifier(**params, random_state=RANDOM_STATE, n_jobs=-1, eval_metric="mlogloss")
        elif model_type == "lightgbm":
            from lightgbm import LGBMClassifier
            return LGBMClassifier(**params, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
        elif model_type == "svm":
            return SVC(**params, random_state=RANDOM_STATE, probability=True)
        elif model_type == "knn":
            return KNeighborsClassifier(**params, n_jobs=-1)
    else:
        if model_type == "rf":
            return RandomForestRegressor(**params, random_state=RANDOM_STATE, n_jobs=-1)
        elif model_type == "gb":
            return GradientBoostingRegressor(**params, random_state=RANDOM_STATE)
        elif model_type == "extra_trees":
            return ExtraTreesRegressor(**params, random_state=RANDOM_STATE, n_jobs=-1)
        elif model_type == "xgboost":
            from xgboost import XGBRegressor
            return XGBRegressor(**params, random_state=RANDOM_STATE, n_jobs=-1)
        elif model_type == "lightgbm":
            from lightgbm import LGBMRegressor
            return LGBMRegressor(**params, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
        elif model_type == "svm":
            return SVR(**params)
        elif model_type == "knn":
            return KNeighborsRegressor(**params, n_jobs=-1)
    raise ValueError(f"Unknown model_type: {model_type}")


def run_hpo_classification(X_train, y_train, X_test, y_test,
                           target: str, approach: str):
    """Run Optuna HPO for classification task."""
    import optuna
    from sklearn.preprocessing import LabelEncoder
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    print(f"\n  Optuna HPO -- {target}/{approach} ({OPTUNA_TRIALS_HPO} trials)...")

    # Label-encode y to 0-indexed classes (required by XGBoost)
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)

    def objective(trial):
        model_type, params = _get_search_space(trial, "classification")
        model = _create_model(model_type, "classification", params)
        n_folds = min(CV_FOLDS, pd.Series(y_train_enc).value_counts().min())
        n_folds = max(2, n_folds)
        scores = cross_val_score(model, X_train, y_train_enc, cv=n_folds,
                                 scoring="f1_macro", n_jobs=-1)
        return scores.mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
                                pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=OPTUNA_TRIALS_HPO, show_progress_bar=False)

    # Train best model
    best = study.best_trial
    model_type, params = _get_search_space_from_trial(best.params)
    best_model = _create_model(model_type, "classification", params)
    best_model.fit(X_train, y_train_enc)

    from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                                  recall_score, balanced_accuracy_score,
                                  cohen_kappa_score, matthews_corrcoef,
                                  confusion_matrix)
    y_pred_enc = best_model.predict(X_test)
    y_pred = le.inverse_transform(y_pred_enc)
    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision_macro": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "recall_macro": round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "f1_macro": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "balanced_accuracy": round(balanced_accuracy_score(y_test, y_pred), 4),
        "cohen_kappa": round(cohen_kappa_score(y_test, y_pred), 4),
        "mcc": round(matthews_corrcoef(y_test, y_pred), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    print(f"    Best F1={best.value:.4f} -- params: {best.params}")

    model_path = MODELS_DIR / f"optuna_{target}_{approach}_{model_type}.joblib"
    joblib.dump(best_model, model_path)

    record_metrics(target, approach, f"optuna_{model_type}", metrics)
    update_registry(target, approach, f"optuna_{model_type}",
                    model_type, str(model_path), metrics, best.params)
    save_optuna_trials(study, target, approach)
    return best_model, metrics


def _get_search_space_from_trial(params: dict):
    """Extract model_type and params from trial params dict (non-mutating)."""
    model_type = params["model_type"]
    params_copy = {k: v for k, v in params.items() if k != "model_type"}
    return model_type, params_copy


def run_hpo_regression(X_train, y_train, X_test, y_test,
                       target: str = "energy", approach: str = "energy"):
    """Run Optuna HPO for regression task."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    print(f"\n  Optuna HPO -- {target}/{approach} ({OPTUNA_TRIALS_HPO} trials)...")

    def objective(trial):
        model_type, params = _get_search_space(trial, "regression")
        model = _create_model(model_type, "regression", params)
        scores = cross_val_score(model, X_train, y_train, cv=CV_FOLDS,
                                 scoring="neg_root_mean_squared_error", n_jobs=-1)
        return -scores.mean()  # minimize RMSE

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
                                pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=OPTUNA_TRIALS_HPO, show_progress_bar=False)

    best = study.best_trial
    model_type, params = _get_search_space_from_trial(best.params)
    best_model = _create_model(model_type, "regression", params)
    best_model.fit(X_train, y_train)

    from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                                  r2_score, explained_variance_score,
                                  max_error, median_absolute_error)
    y_pred = best_model.predict(X_test)
    metrics = {
        "rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
        "mae": round(mean_absolute_error(y_test, y_pred), 4),
        "r2": round(r2_score(y_test, y_pred), 4),
        "explained_variance": round(explained_variance_score(y_test, y_pred), 4),
        "max_error": round(max_error(y_test, y_pred), 4),
        "median_ae": round(median_absolute_error(y_test, y_pred), 4),
    }
    print(f"    Best RMSE={best.value:.4f} -- params: {best.params}")

    model_path = MODELS_DIR / f"optuna_{target}_{approach}_{model_type}.joblib"
    joblib.dump(best_model, model_path)

    record_metrics(target, approach, f"optuna_{model_type}", metrics)
    update_registry(target, approach, f"optuna_{model_type}",
                    model_type, str(model_path), metrics, best.params)
    save_optuna_trials(study, target, approach)
    return best_model, metrics


def run_hpo_all():
    """Run HPO for all targets."""
    from data_loader import (get_thermal_asis_split, get_thermal_interp_split,
                              get_energy_split)

    print("=" * 60)
    print("Optuna Hyperparameter Optimization")
    print("=" * 60)

    # Thermal as-is
    print("\n--- Thermal as-is ---")
    X_train, X_test, y_train, y_test = get_thermal_asis_split()
    run_hpo_classification(X_train, y_train, X_test, y_test, "thermal", "asis")

    # Thermal interpolated
    print("\n--- Thermal interpolated ---")
    try:
        X_train, X_test, y_train, y_test = get_thermal_interp_split()
        run_hpo_classification(X_train, y_train, X_test, y_test, "thermal", "interp")
    except FileNotFoundError:
        print("  Interpolated data not found. Run interpolate_votes.py first.")

    # Energy
    print("\n--- Energy ---")
    X_train, X_test, y_train, y_test = get_energy_split()
    run_hpo_regression(X_train, y_train, X_test, y_test)

    print("\n" + "=" * 60)
    print("HPO complete!")
    print("=" * 60)


if __name__ == "__main__":
    run_hpo_all()
