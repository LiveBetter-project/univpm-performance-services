"""Run HPO for thermal interp + energy with 50 trials, no SVM."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.dirname(__file__))

import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    balanced_accuracy_score, cohen_kappa_score, matthews_corrcoef,
    confusion_matrix, mean_squared_error, mean_absolute_error,
    r2_score, explained_variance_score, max_error, median_absolute_error,
)

from config import CV_FOLDS, RANDOM_STATE, MODELS_DIR
from tracking import record_metrics, update_registry, save_optuna_trials

warnings.filterwarnings("ignore")

TRIALS = 20
CV_FOLDS_FAST = 3
MODELS_NO_SVM = ["rf", "gb", "extra_trees", "xgboost", "lightgbm", "knn"]


def _get_search_space(trial, task):
    model_type = trial.suggest_categorical("model_type", MODELS_NO_SVM)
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
    elif model_type == "knn":
        params["n_neighbors"] = trial.suggest_int("n_neighbors", 3, 30)
        params["weights"] = trial.suggest_categorical("weights", ["uniform", "distance"])
        params["p"] = trial.suggest_int("p", 1, 2)
    return model_type, params


def _create_model(model_type, task, params):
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
        elif model_type == "knn":
            return KNeighborsRegressor(**params, n_jobs=-1)
    raise ValueError(f"Unknown model_type: {model_type}")


def _params_from_trial(params):
    model_type = params["model_type"]
    return model_type, {k: v for k, v in params.items() if k != "model_type"}


def run_thermal_interp_hpo():
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    from data_loader import get_thermal_interp_split

    print("\n--- Thermal interpolated HPO (20 trials, 3-fold CV, no SVM) ---")
    X_train, X_test, y_train, y_test = get_thermal_interp_split()
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)

    trial_count = [0]
    def objective(trial):
        trial_count[0] += 1
        model_type, params = _get_search_space(trial, "classification")
        model = _create_model(model_type, "classification", params)
        n_folds = min(CV_FOLDS_FAST, pd.Series(y_train_enc).value_counts().min())
        n_folds = max(2, n_folds)
        scores = cross_val_score(model, X_train, y_train_enc, cv=n_folds,
                                 scoring="f1_macro", n_jobs=-1)
        print(f"    Trial {trial_count[0]}/{TRIALS}: {model_type} F1={scores.mean():.4f}")
        return scores.mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
                                pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=TRIALS, show_progress_bar=False)

    best = study.best_trial
    model_type, params = _params_from_trial(best.params)
    best_model = _create_model(model_type, "classification", params)
    best_model.fit(X_train, y_train_enc)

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
    print(f"    Best F1={best.value:.4f} -- model: {model_type}, params: {best.params}")

    model_path = MODELS_DIR / f"optuna_thermal_interp_{model_type}.joblib"
    joblib.dump(best_model, model_path)
    record_metrics("thermal", "interp", f"optuna_{model_type}", metrics)
    update_registry("thermal", "interp", f"optuna_{model_type}",
                    model_type, str(model_path), metrics, best.params)
    save_optuna_trials(study, "thermal", "interp")
    return best_model, metrics


def run_energy_hpo():
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    from data_loader import get_energy_split

    print("\n--- Energy HPO (20 trials, 3-fold CV, no SVM) ---")
    X_train, X_test, y_train, y_test = get_energy_split()
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    trial_count = [0]
    def objective(trial):
        trial_count[0] += 1
        model_type, params = _get_search_space(trial, "regression")
        model = _create_model(model_type, "regression", params)
        scores = cross_val_score(model, X_train, y_train, cv=CV_FOLDS_FAST,
                                 scoring="neg_root_mean_squared_error", n_jobs=-1)
        rmse = -scores.mean()
        print(f"    Trial {trial_count[0]}/{TRIALS}: {model_type} RMSE={rmse:.2f}")
        return rmse

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
                                pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=TRIALS, show_progress_bar=False)

    best = study.best_trial
    model_type, params = _params_from_trial(best.params)
    best_model = _create_model(model_type, "regression", params)
    best_model.fit(X_train, y_train)

    y_pred = best_model.predict(X_test)
    metrics = {
        "rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
        "mae": round(mean_absolute_error(y_test, y_pred), 4),
        "r2": round(r2_score(y_test, y_pred), 4),
        "explained_variance": round(explained_variance_score(y_test, y_pred), 4),
        "max_error": round(max_error(y_test, y_pred), 4),
        "median_ae": round(median_absolute_error(y_test, y_pred), 4),
    }
    print(f"    Best RMSE={best.value:.4f} -- model: {model_type}, params: {best.params}")

    model_path = MODELS_DIR / f"optuna_energy_energy_{model_type}.joblib"
    joblib.dump(best_model, model_path)
    record_metrics("energy", "energy", f"optuna_{model_type}", metrics)
    update_registry("energy", "energy", f"optuna_{model_type}",
                    model_type, str(model_path), metrics, best.params)
    save_optuna_trials(study, "energy", "energy")
    return best_model, metrics


if __name__ == "__main__":
    t0 = time.time()
    for name, func in [("thermal_interp", run_thermal_interp_hpo), ("energy", run_energy_hpo)]:
        try:
            func()
        except Exception as e:
            print(f"\n  ERROR in {name} HPO: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n{'='*60}")
    print(f"HPO complete! Total: {(time.time()-t0)/60:.1f} min")
    print(f"{'='*60}")
