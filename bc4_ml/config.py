"""Configuration for BC4 ML pipeline — paths, constants, GPU detection."""

import os
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ORIGINAL_DATA_DIR = DATA_DIR / "original"
INTERPOLATED_DATA_DIR = DATA_DIR / "interpolated"
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = RESULTS_DIR / "models"
METRICS_DIR = RESULTS_DIR / "metrics"
HISTORY_DIR = RESULTS_DIR / "history"
EDA_DIR = RESULTS_DIR / "eda"
FIGURES_DIR = RESULTS_DIR / "figures"

# Source data path (original BC4 data location)
SOURCE_DATA_DIR = Path(r"C:\Users\utente\Desktop\Projects\LiveBetter\Data\BC4")

# ── Ensure result dirs exist ─────────────────────────────────────────────────
for d in [MODELS_DIR, METRICS_DIR, HISTORY_DIR, EDA_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Data files ───────────────────────────────────────────────────────────────
SENSOR_FILE = ORIGINAL_DATA_DIR / "sensor_clean.csv"
CONSUMO_FILE = ORIGINAL_DATA_DIR / "consumo_clean.csv"
VOTES_FILE = ORIGINAL_DATA_DIR / "votes_bc4.csv"
MERGED_ML_FILE = ORIGINAL_DATA_DIR / "merged_ml.csv"
DF_FEATURES_FILE = ORIGINAL_DATA_DIR / "df_features.csv"

# Interpolated outputs
SENSOR_INTERP_FILE = INTERPOLATED_DATA_DIR / "sensor_with_votes_interp.csv"
FEATURES_INTERP_FILE = INTERPOLATED_DATA_DIR / "df_features_interp.csv"

# ── Constants ────────────────────────────────────────────────────────────────
APARTMENTS = ["v1_B", "v2_E", "v3_R", "v4_A"]
ROOMS = ["Bedroom", "Office", "Living Room", "Exterior", "Kitchen"]
SENSOR_TYPES = ["HOBO", "BAPPU", "AWAIR", "ZONE"]
THERMAL_RANGE = (-3, 3)  # clip range for interpolated votes
RANDOM_STATE = 42
TEST_SIZE = 0.30
CV_FOLDS = 5
AUTOML_TIME_BUDGET = 300  # seconds for FLAML
OPTUNA_TRIALS_HPO = 100
OPTUNA_TRIALS_LSTM = 30
LSTM_EPOCHS = 100
LSTM_PATIENCE = 10

# ── GPU detection ────────────────────────────────────────────────────────────
def get_device():
    """Detect and return the best available torch device."""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"GPU detected: {gpu_name}")
            return torch.device("cuda")
    except ImportError:
        pass
    print("No GPU available, using CPU")
    return "cpu"


if __name__ == "__main__":
    print(f"Base directory: {BASE_DIR}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Results directory: {RESULTS_DIR}")
    print(f"Device: {get_device()}")
