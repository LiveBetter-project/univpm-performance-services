"""Compute median AE for DL GRU energy regression — retrains with reported best params."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, explained_variance_score, median_absolute_error

from config import LSTM_EPOCHS, LSTM_PATIENCE, RANDOM_STATE, get_device
from dl_models import create_dl_model
from data_loader import get_energy_split

# Reported best params from BC4_ML_PIPELINE_REPORT.md
BEST_PARAMS = {
    "architecture": "gru",
    "hidden_size": 47,
    "num_layers": 1,
    "dropout": 0.029,
    "learning_rate": 0.0054,
    "batch_size": 32,
    "lookback_window": 12,
}

def create_sequences(X, y, lookback):
    X_seq, y_seq = [], []
    for i in range(lookback, len(X)):
        X_seq.append(X[i - lookback:i])
        y_seq.append(y[i])
    return np.array(X_seq), np.array(y_seq)

def main():
    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    device = get_device()

    X_train, X_test, y_train, y_test = get_energy_split()
    X_train = X_train.values.astype(np.float32)
    X_test = X_test.values.astype(np.float32)
    y_train = y_train.values.astype(np.float32)
    y_test = y_test.values.astype(np.float32)

    # Scale features (same as lstm_train.py)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Train/val split (80/20, chronological)
    split_idx = int(len(X_train_s) * 0.8)
    X_tr, X_val = X_train_s[:split_idx], X_train_s[split_idx:]
    y_tr, y_val = y_train[:split_idx], y_train[split_idx:]

    lookback = BEST_PARAMS["lookback_window"]
    X_tr_seq, y_tr_seq = create_sequences(X_tr, y_tr, lookback)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, lookback)

    dev = torch.device(device) if isinstance(device, str) else device
    X_tr_t = torch.FloatTensor(X_tr_seq).to(dev)
    y_tr_t = torch.FloatTensor(y_tr_seq).unsqueeze(1).to(dev)
    X_val_t = torch.FloatTensor(X_val_seq).to(dev)
    y_val_t = torch.FloatTensor(y_val_seq).unsqueeze(1).to(dev)

    model = create_dl_model("gru", X_tr_seq.shape[2], BEST_PARAMS, "regression", 1).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=BEST_PARAMS["learning_rate"])
    criterion = nn.MSELoss()

    train_ds = TensorDataset(X_tr_t, y_tr_t)
    train_loader = DataLoader(train_ds, batch_size=BEST_PARAMS["batch_size"], shuffle=True)

    best_val_loss = float("inf")
    patience = 0
    best_state = None

    for epoch in range(LSTM_EPOCHS):
        model.train()
        for Xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= LSTM_PATIENCE:
                break

    if best_state:
        model.load_state_dict(best_state)

    # Evaluate on test set
    X_test_seq, y_test_seq = create_sequences(X_test_s, y_test, lookback)
    X_test_t = torch.FloatTensor(X_test_seq).to(dev)

    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_t).cpu().numpy().flatten()

    y_true = y_test_seq
    abs_errors = np.abs(y_true - y_pred)

    print(f"\n=== DL GRU Energy Regression (retrained) ===")
    print(f"  Samples (test): {len(y_true)}")
    print(f"  RMSE:           {np.sqrt(mean_squared_error(y_true, y_pred)):.2f} Wh")
    print(f"  MAE:            {mean_absolute_error(y_true, y_pred):.2f} Wh")
    print(f"  Median AE:      {median_absolute_error(y_true, y_pred):.2f} Wh")
    print(f"  R²:             {r2_score(y_true, y_pred):.4f}")
    print(f"  Explained Var:  {explained_variance_score(y_true, y_pred):.4f}")
    print(f"  Max error:      {abs_errors.max():.2f} Wh")
    print(f"  Min error:      {abs_errors.min():.2f} Wh")
    print(f"  P25 error:      {np.percentile(abs_errors, 25):.2f} Wh")
    print(f"  P75 error:      {np.percentile(abs_errors, 75):.2f} Wh")
    print(f"  P95 error:      {np.percentile(abs_errors, 95):.2f} Wh")
    print(f"  MAPE:           {np.mean(abs_errors / np.clip(y_true, 1, None)) * 100:.2f}%")

if __name__ == "__main__":
    main()
