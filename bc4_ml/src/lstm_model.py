"""PyTorch LSTM model definition for BC4 time-series prediction.

Supports both classification (thermal votes) and regression (energy consumption).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """LSTM model for time-series classification or regression.

    Args:
        input_size: Number of features per timestep
        hidden_size: LSTM hidden state size
        num_layers: Number of LSTM layers
        dropout: Dropout between LSTM layers
        output_size: Number of output classes (classification) or 1 (regression)
        task: 'classification' or 'regression'
    """

    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.2,
                 output_size: int = 7, task: str = "classification"):
        super().__init__()
        self.task = task
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        lstm_out, (hidden, cell) = self.lstm(x)
        # Use last timestep output
        last_out = lstm_out[:, -1, :]
        out = self.dropout(last_out)
        out = self.fc(out)
        return out


def create_lstm_model(input_size: int, params: dict, task: str,
                      n_classes: int = 7) -> LSTMModel:
    """Create LSTM model from Optuna params dict."""
    output_size = n_classes if task == "classification" else 1
    return LSTMModel(
        input_size=input_size,
        hidden_size=params.get("hidden_size", 64),
        num_layers=params.get("num_layers", 2),
        dropout=params.get("dropout", 0.2),
        output_size=output_size,
        task=task,
    )
