"""Shared fixtures for BC4 ML pipeline tests.

Uses synthetic data so tests run without the real BC4 CSV files.
"""

import sys
import os
import tempfile
import json
from pathlib import Path

import pandas as pd
import numpy as np
import pytest

# Add bc4_ml to path so src modules are importable
BC4_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BC4_DIR))


@pytest.fixture
def synthetic_votes():
    """Minimal votes DataFrame matching votes_bc4.csv schema."""
    dates = pd.date_range("2025-01-01", periods=30, freq="4h")
    return pd.DataFrame({
        "created_at": dates,
        "apartment": ["v1_B"] * 15 + ["v3_R"] * 15,
        "room": ["Bedroom"] * 30,
        "thermal": np.repeat([-2, -1, 0, 1, 2, 3, 0, -1, 0, 1], 3),
    })


@pytest.fixture
def synthetic_sensor():
    """Minimal sensor DataFrame matching sensor_clean.csv schema."""
    dates = pd.date_range("2025-01-01", periods=100, freq="30min")
    return pd.DataFrame({
        "timestamp": dates,
        "apartment": ["v1_B"] * 50 + ["v3_R"] * 50,
        "room": ["Bedroom"] * 40 + ["Exterior"] * 10 + ["Bedroom"] * 40 + ["Exterior"] * 10,
        "temp_c": np.random.RandomState(42).uniform(18, 25, 100),
        "rh_pct": np.random.RandomState(42).uniform(40, 60, 100),
    })


@pytest.fixture
def synthetic_features():
    """Minimal df_features DataFrame with as-is thermal votes."""
    rng = np.random.RandomState(42)
    n = 50
    return pd.DataFrame({
        "indoor_temp": rng.uniform(18, 25, n),
        "indoor_rh": rng.uniform(40, 60, n),
        "outdoor_temp": rng.uniform(5, 30, n),
        "hour": rng.randint(0, 24, n),
        "day_of_week": rng.randint(0, 7, n),
        "season_code": rng.randint(0, 4, n),
        "thermal": rng.choice([-2, -1, 0, 1, 2], n),
    })


@pytest.fixture
def synthetic_features_interp():
    """Minimal interpolated features DataFrame with thermal_interp column."""
    rng = np.random.RandomState(42)
    n = 200
    return pd.DataFrame({
        "indoor_temp": rng.uniform(18, 25, n),
        "indoor_rh": rng.uniform(40, 60, n),
        "outdoor_temp": rng.uniform(5, 30, n),
        "hour": rng.randint(0, 24, n),
        "day_of_week": rng.randint(0, 7, n),
        "season_code": rng.randint(0, 4, n),
        "thermal_interp": rng.choice([-2, -1, 0, 1, 2, 3], n, p=[0.05, 0.33, 0.44, 0.12, 0.04, 0.02]),
    })


@pytest.fixture
def tmp_metrics_dir(tmp_path, monkeypatch):
    """Redirect config paths to a temp directory for tracking tests."""
    import config
    monkeypatch.setattr(config, "METRICS_DIR", tmp_path / "metrics")
    monkeypatch.setattr(config, "HISTORY_DIR", tmp_path / "history")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    # Also patch tracking module since it imports these at module level
    import tracking
    monkeypatch.setattr(tracking, "METRICS_DIR", tmp_path / "metrics")
    monkeypatch.setattr(tracking, "HISTORY_DIR", tmp_path / "history")
    monkeypatch.setattr(tracking, "MODELS_DIR", tmp_path / "models")
    (tmp_path / "metrics").mkdir()
    (tmp_path / "history").mkdir()
    (tmp_path / "models").mkdir()
    return tmp_path
