"""LSTM training pipeline with Optuna HPO and training history logging.

Trains LSTM models for thermal classification (as-is + interpolated)
and energy regression, with GPU acceleration via PyTorch.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import time
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    balanced_accuracy_score, cohen_kappa_score, matthews_corrcoef,
    confusion_matrix, mean_squared_error, mean_absolute_error,
    r2_score, explained_variance_score,
)

from config import (
    OPTUNA_TRIALS_LSTM, LSTM_EPOCHS, LSTM_PATIENCE,
    RANDOM_STATE, MODELS_DIR, get_device,
)
from tracking import record_metrics, update_registry, save_optuna_trials, TrainingHistory

warnings.filterwarnings("ignore")


def create_sequences(X: np.ndarray, y: np.ndarray, lookback: int):
    """Create sliding-window sequences for LSTM input.

    Args:
        X: feature array (n_samples, n_features)
        y: target array (n_samples,)
        lookback: number of timesteps to look back

    Returns:
        X_seq: (n_sequences, lookback, n_features)
        y_seq: (n_sequences,)
    """
    X_seq, y_seq = [], []
    for i in range(lookback, len(X)):
        X_seq.append(X[i - lookback:i])
        y_seq.append(y[i])
    return np.array(X_seq), np.array(y_seq)


def train_lstm_single(X_train, y_train, X_val, y_val, params: dict,
                      task: str, n_classes: int, device: str):
    """Train a single LSTM model with given params.

    Returns trained model and training history.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from dl_models import create_dl_model

    lookback = params.get("lookback_window", 24)
    batch_size = params.get("batch_size", 32)
    lr = params.get("learning_rate", 0.001)

    # Create sequences
    X_train_seq, y_train_seq = create_sequences(X_train, y_train, lookback)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, lookback)

    if len(X_train_seq) == 0 or len(X_val_seq) == 0:
        raise ValueError(f"Not enough data for lookback={lookback}")

    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train_seq)
    X_val_t = torch.FloatTensor(X_val_seq)

    if task == "classification":
        # Shift labels to 0-indexed for CrossEntropy
        y_min = int(min(y_train_seq.min(), y_val_seq.min()))
        y_train_t = torch.LongTensor(y_train_seq.astype(int) - y_min)
        y_val_t = torch.LongTensor(y_val_seq.astype(int) - y_min)
        n_classes_actual = int(max(y_train_seq.max(), y_val_seq.max()) - y_min + 1)
    else:
        y_train_t = torch.FloatTensor(y_train_seq).unsqueeze(1)
        y_val_t = torch.FloatTensor(y_val_seq).unsqueeze(1)
        n_classes_actual = 1

    # Move to device
    torch_device = torch.device(device) if isinstance(device, str) else device
    X_train_t = X_train_t.to(torch_device)
    y_train_t = y_train_t.to(torch_device)
    X_val_t = X_val_t.to(torch_device)
    y_val_t = y_val_t.to(torch_device)

    if task == "classification":
        class_counts = np.bincount(y_train_t.cpu().numpy(), minlength=n_classes_actual)
        class_weights = torch.FloatTensor(
            len(y_train_t) / (n_classes_actual * class_counts.clip(min=1))
        ).to(torch_device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.MSELoss()

    # Create model
    input_size = X_train_seq.shape[2]
    architecture = params.get("architecture", "lstm")
    model = create_dl_model(architecture, input_size, params, task, n_classes_actual)
    model = model.to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # DataLoader
    train_ds = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    # Training history
    history = TrainingHistory("placeholder", "placeholder")

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(LSTM_EPOCHS):
        model.train()
        epoch_loss = 0
        n_batches = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        train_loss = epoch_loss / max(n_batches, 1)

        # Validation
        model.eval()
        with torch.no_grad():
            val_output = model(X_val_t)
            val_loss = criterion(val_output, y_val_t).item()

            if task == "classification":
                val_pred = val_output.argmax(dim=1).cpu().numpy()
                val_metric = accuracy_score(y_val_t.cpu().numpy(), val_pred)
            else:
                val_pred = val_output.cpu().numpy().flatten()
                val_metric = r2_score(y_val_t.cpu().numpy(), val_pred)

        # Track history
        train_metric = val_metric  # approximate (no separate train eval for speed)
        history.log_epoch(epoch, train_loss, val_loss, train_metric, val_metric, lr)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= LSTM_PATIENCE:
                break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, y_min if task == "classification" else 0


def evaluate_lstm(model, X_test, y_test, task: str, y_min: int, device: str,
                  lookback: int):
    """Evaluate trained LSTM on test data."""
    import torch

    X_test_seq, y_test_seq = create_sequences(X_test, y_test, lookback)
    if len(X_test_seq) == 0:
        raise ValueError(f"Not enough test data for lookback={lookback}")

    torch_device = torch.device(device) if isinstance(device, str) else device
    X_test_t = torch.FloatTensor(X_test_seq).to(torch_device)

    model.eval()
    with torch.no_grad():
        output = model(X_test_t)

        if task == "classification":
            y_pred = output.argmax(dim=1).cpu().numpy()
            y_true = y_test_seq.astype(int) - y_min
            metrics = {
                "accuracy": round(accuracy_score(y_true, y_pred), 4),
                "precision_macro": round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
                "recall_macro": round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4),
                "f1_macro": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
                "balanced_accuracy": round(balanced_accuracy_score(y_true, y_pred), 4),
                "cohen_kappa": round(cohen_kappa_score(y_true, y_pred), 4),
                "mcc": round(matthews_corrcoef(y_true, y_pred), 4),
                "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            }
        else:
            y_pred = output.cpu().numpy().flatten()
            y_true = y_test_seq
            metrics = {
                "rmse": round(np.sqrt(mean_squared_error(y_true, y_pred)), 4),
                "mae": round(mean_absolute_error(y_true, y_pred), 4),
                "r2": round(r2_score(y_true, y_pred), 4),
                "explained_variance": round(explained_variance_score(y_true, y_pred), 4),
            }
    return metrics


def run_lstm_optuna(X_train, y_train, X_test, y_test, target: str,
                    approach: str, task: str):
    """Run Optuna HPO for LSTM training."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    device = get_device()
    print(f"\n  LSTM Optuna HPO -- {target}/{approach} ({OPTUNA_TRIALS_LSTM} trials)...")
    print(f"    Device: {device}")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Determine n_classes
    if task == "classification":
        y_all = np.concatenate([y_train, y_test])
        n_classes = int(y_all.max() - y_all.min() + 1)
    else:
        n_classes = 1

    # Split training data into train/val for LSTM
    split_idx = int(len(X_train_scaled) * 0.8)
    X_tr, X_val = X_train_scaled[:split_idx], X_train_scaled[split_idx:]
    y_tr, y_val = y_train[:split_idx], y_train[split_idx:]

    def objective(trial):
        params = {
            "architecture": trial.suggest_categorical("architecture", ["lstm", "gru", "cnn_lstm", "transformer"]),
            "hidden_size": trial.suggest_int("hidden_size", 32, 128),
            "num_layers": trial.suggest_int("num_layers", 1, 3),
            "dropout": trial.suggest_float("dropout", 0.0, 0.5),
            "learning_rate": trial.suggest_float("learning_rate", 0.0001, 0.01, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
            "lookback_window": trial.suggest_categorical("lookback_window", [12, 24, 48]),
        }

        try:
            model, history, y_min = train_lstm_single(
                X_tr, y_tr, X_val, y_val, params, task, n_classes, device
            )
            # Use best val metric as objective
            best_val = min(h.records, key=lambda r: r["val_loss"])
            if task == "classification":
                return best_val["val_metric"]  # maximize accuracy
            else:
                return best_val["val_loss"]  # minimize loss
        except Exception as e:
            return 0.0 if task == "classification" else 1e6

    direction = "maximize" if task == "classification" else "minimize"
    study = optuna.create_study(direction=direction,
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
                                pruner=optuna.pruners.MedianPruner())
    study.optimize(objective, n_trials=OPTUNA_TRIALS_LSTM, show_progress_bar=False)

    # Train final model with best params
    best_params = study.best_trial.params
    print(f"    Best params: {best_params}")

    model, history, y_min = train_lstm_single(
        X_tr, y_tr, X_val, y_val, best_params, task, n_classes, device
    )

    # Evaluate on test set
    metrics = evaluate_lstm(model, X_test_scaled, y_test, task, y_min, device,
                            best_params.get("lookback_window", 24))

    # Save
    import torch
    arch = best_params.get("architecture", "lstm")
    model_path = MODELS_DIR / f"dl_{arch}_{target}_{approach}.pt"
    torch.save({
        "model_state": model.state_dict(),
        "params": best_params,
        "scaler": scaler,
        "y_min": y_min,
        "task": task,
        "architecture": arch,
    }, model_path)

    # Save history
    history.target = target
    history.approach = approach
    history.save()

    model_label = f"dl_{arch}"
    record_metrics(target, approach, model_label, metrics)
    update_registry(target, approach, model_label,
                    arch.upper(), str(model_path), metrics, best_params)
    save_optuna_trials(study, target, approach)

    print(f"    {arch.upper()} {target}/{approach} -- metrics: {metrics}")
    return model, metrics


def run_lstm_all():
    """Run DL training for all targets (LSTM, GRU, CNN-LSTM, Transformer via Optuna)."""
    from data_loader import (get_thermal_asis_split, get_thermal_interp_split,
                              get_energy_split)

    print("=" * 60)
    print("Deep Learning Training with Optuna HPO (LSTM/GRU/CNN-LSTM/Transformer)")
    print("=" * 60)

    # Thermal as-is
    print("\n--- Thermal as-is ---")
    X_train, X_test, y_train, y_test = get_thermal_asis_split()
    run_lstm_optuna(X_train.values, y_train.values, X_test.values, y_test.values,
                    "thermal", "asis", "classification")

    # Thermal interpolated
    print("\n--- Thermal interpolated ---")
    try:
        X_train, X_test, y_train, y_test = get_thermal_interp_split()
        run_lstm_optuna(X_train.values, y_train.values, X_test.values, y_test.values,
                        "thermal", "interp", "classification")
    except FileNotFoundError:
        print("  Interpolated data not found. Run interpolate_votes.py first.")

    # Energy
    print("\n--- Energy ---")
    X_train, X_test, y_train, y_test = get_energy_split()
    run_lstm_optuna(X_train.values, y_train.values, X_test.values, y_test.values,
                    "energy", "energy", "regression")

    print("\n" + "=" * 60)
    print("Deep Learning training complete!")
    print("=" * 60)


if __name__ == "__main__":
    run_lstm_all()
