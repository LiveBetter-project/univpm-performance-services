"""Centralized training history & metrics recorder.

All model training artifacts flow through this module to ensure
consistent persistence and easy comparison across experiments.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import json
import pickle
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import METRICS_DIR, HISTORY_DIR, MODELS_DIR


# -- Metrics recorder ---------------------------------------------------------

def record_metrics(target: str, approach: str, model_name: str,
                   metrics: dict, cv_results: dict = None) -> Path:
    """Save model evaluation metrics as JSON.

    Args:
        target: 'thermal' or 'energy'
        approach: 'asis', 'interp', or 'energy'
        model_name: e.g. 'pycaret_xgboost', 'flaml_lgbm', 'optuna_rf', 'lstm'
        metrics: dict of metric name -> value
        cv_results: optional dict with cross-validation mean/std

    Returns:
        Path to saved JSON file.
    """
    payload = {
        "target": target,
        "approach": approach,
        "model_name": model_name,
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics,
    }
    if cv_results:
        payload["cv"] = cv_results

    fname = f"{target}_{approach}_{model_name}.json"
    path = METRICS_DIR / fname
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"  Metrics saved -> {path.name}")
    return path


# -- Training history logger --------------------------------------------------

class TrainingHistory:
    """Records per-epoch training metrics for LSTM models."""

    def __init__(self, target: str, approach: str):
        self.target = target
        self.approach = approach
        self.records = []

    def log_epoch(self, epoch: int, train_loss: float, val_loss: float,
                  train_metric: float = None, val_metric: float = None,
                  learning_rate: float = None, epoch_time: float = None):
        self.records.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_metric": train_metric,
            "val_metric": val_metric,
            "learning_rate": learning_rate,
            "epoch_time_s": epoch_time,
        })

    def save(self) -> tuple[Path, Path]:
        """Save history as JSON and CSV. Returns (json_path, csv_path)."""
        stem = f"{self.target}_{self.approach}_dl_history"
        json_path = HISTORY_DIR / f"{stem}.json"
        csv_path = HISTORY_DIR / f"{stem}.csv"

        json_path.write_text(
            json.dumps(self.records, indent=2, default=str), encoding="utf-8"
        )
        df = pd.DataFrame(self.records)
        df.to_csv(csv_path, index=False)
        print(f"  Training history saved -> {stem}.json/.csv ({len(self.records)} epochs)")
        return json_path, csv_path


# -- Optuna trial tracker -----------------------------------------------------

def save_optuna_trials(study, target: str, approach: str) -> tuple[Path, Path, Path]:
    """Save Optuna study trials, best trial summary, and pickled study.

    Returns:
        (trials_csv_path, best_json_path, study_pickle_path)
    """
    stem = f"{target}_{approach}_optuna"
    trials_csv = HISTORY_DIR / f"{stem}_trials.csv"
    best_json = HISTORY_DIR / f"{stem}_best.json"
    study_pkl = MODELS_DIR / f"{stem}_study.pkl"

    # All trials
    trials_data = []
    for trial in study.trials:
        row = {"trial_number": trial.number, "value": trial.value}
        row.update(trial.params)
        trials_data.append(row)
    pd.DataFrame(trials_data).to_csv(trials_csv, index=False)

    # Best trial
    best = study.best_trial
    best_payload = {
        "target": target,
        "approach": approach,
        "best_trial_number": best.number,
        "best_value": best.value,
        "best_params": best.params,
        "n_trials": len(study.trials),
        "timestamp": datetime.now().isoformat(),
    }
    best_json.write_text(json.dumps(best_payload, indent=2, default=str),
                         encoding="utf-8")

    # Pickled study for resumption
    with open(study_pkl, "wb") as f:
        pickle.dump(study, f)

    print(f"  Optuna trials saved -> {stem}_trials.csv ({len(trials_data)} trials)")
    return trials_csv, best_json, study_pkl


# -- Model registry -----------------------------------------------------------

def update_registry(target: str, approach: str, model_name: str,
                    algorithm: str, file_path: str, metrics: dict,
                    hyperparams: dict = None) -> Path:
    """Add or update an entry in the central model registry."""
    registry_path = MODELS_DIR / "registry.json"
    if registry_path.exists():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    else:
        registry = {"models": []}

    entry = {
        "target": target,
        "approach": approach,
        "model_name": model_name,
        "algorithm": algorithm,
        "file_path": file_path,
        "metrics": metrics,
        "hyperparams": hyperparams or {},
        "training_date": datetime.now().isoformat(),
    }

    # Replace existing entry with same target+approach+model_name, or append
    key = (target, approach, model_name)
    registry["models"] = [
        e for e in registry["models"]
        if (e["target"], e["approach"], e["model_name"]) != key
    ]
    registry["models"].append(entry)

    registry_path.write_text(json.dumps(registry, indent=2, default=str),
                             encoding="utf-8")
    print(f"  Registry updated -> {model_name} ({target}/{approach})")
    return registry_path
