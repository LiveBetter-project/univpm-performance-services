"""PyTorch deep learning models for BC4 time-series prediction.

Supports LSTM, GRU, CNN-LSTM, and Transformer architectures
for both classification (thermal votes) and regression (energy consumption).

Created by Dr-Who
"""

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """LSTM model for time-series classification or regression."""

    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.2,
                 output_size: int = 7, task: str = "classification"):
        super().__init__()
        self.task = task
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
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]
        out = self.dropout(last_out)
        return self.fc(out)


class GRUModel(nn.Module):
    """GRU model for time-series classification or regression."""

    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.2,
                 output_size: int = 7, task: str = "classification"):
        super().__init__()
        self.task = task
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        gru_out, _ = self.gru(x)
        last_out = gru_out[:, -1, :]
        out = self.dropout(last_out)
        return self.fc(out)


class CNNLSTMModel(nn.Module):
    """CNN-LSTM hybrid: 1D conv layers extract local patterns, LSTM captures temporal dynamics."""

    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.2,
                 output_size: int = 7, task: str = "classification"):
        super().__init__()
        self.task = task

        # 1D CNN feature extractor
        self.conv1 = nn.Conv1d(input_size, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)

        # LSTM on conv features
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (batch, seq_len, input_size) -> conv needs (batch, input_size, seq_len)
        x = x.permute(0, 2, 1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        # Back to (batch, seq_len, features)
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]
        out = self.dropout(last_out)
        return self.fc(out)


class TransformerModel(nn.Module):
    """Transformer encoder for time-series classification or regression."""

    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, dropout: float = 0.2,
                 output_size: int = 7, task: str = "classification",
                 nhead: int = 4):
        super().__init__()
        self.task = task

        # Project input to model dimension
        self.input_proj = nn.Linear(input_size, hidden_size)

        # Positional encoding (learned)
        self.pos_encoder = nn.Parameter(torch.randn(1, 500, hidden_size) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=nhead,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        seq_len = x.size(1)
        x = self.input_proj(x)
        x = x + self.pos_encoder[:, :seq_len, :]
        x = self.transformer(x)
        last_out = x[:, -1, :]
        out = self.dropout(last_out)
        return self.fc(out)


MODEL_REGISTRY = {
    "lstm": LSTMModel,
    "gru": GRUModel,
    "cnn_lstm": CNNLSTMModel,
    "transformer": TransformerModel,
}


def create_dl_model(architecture: str, input_size: int, params: dict,
                    task: str, n_classes: int = 7):
    """Create a deep learning model from architecture name + params.

    Args:
        architecture: 'lstm', 'gru', 'cnn_lstm', or 'transformer'
        input_size: number of features per timestep
        params: dict with hidden_size, num_layers, dropout
        task: 'classification' or 'regression'
        n_classes: number of output classes (classification) or 1 (regression)
    """
    output_size = n_classes if task == "classification" else 1
    model_cls = MODEL_REGISTRY.get(architecture, LSTMModel)
    return model_cls(
        input_size=input_size,
        hidden_size=params.get("hidden_size", 64),
        num_layers=params.get("num_layers", 2),
        dropout=params.get("dropout", 0.2),
        output_size=output_size,
        task=task,
    )
