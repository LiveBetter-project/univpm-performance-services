"""Data loader for BC4 ML pipeline.

Loads and prepares data for three pipelines:
  1. Thermal vote classification (as-is) -- from merged_ml.csv
  2. Thermal vote classification (interpolated) -- from interpolated data
  3. Energy consumption regression -- from consumo_clean.csv + sensor data
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from config import (
    SENSOR_FILE, CONSUMO_FILE, VOTES_FILE, MERGED_ML_FILE, DF_FEATURES_FILE,
    SENSOR_INTERP_FILE, FEATURES_INTERP_FILE,
    RANDOM_STATE, TEST_SIZE,
)


def load_sensor() -> pd.DataFrame:
    """Load sensor_clean.csv with parsed timestamps."""
    df = pd.read_csv(SENSOR_FILE, parse_dates=["timestamp"])
    return df


def load_consumo() -> pd.DataFrame:
    """Load consumo_clean.csv with parsed timestamps."""
    df = pd.read_csv(CONSUMO_FILE, parse_dates=["timestamp"])
    return df


def load_votes() -> pd.DataFrame:
    """Load votes_bc4.csv with parsed timestamps."""
    df = pd.read_csv(VOTES_FILE, parse_dates=["created_at"])
    return df


def load_merged_ml() -> pd.DataFrame:
    """Load merged_ml.csv -- the as-is ML dataset."""
    df = pd.read_csv(MERGED_ML_FILE, parse_dates=["created_at"])
    return df


def load_df_features() -> pd.DataFrame:
    """Load df_features.csv -- the pre-engineered feature table."""
    df = pd.read_csv(DF_FEATURES_FILE)
    return df


def load_sensor_interp() -> pd.DataFrame:
    """Load interpolated sensor+votes data."""
    df = pd.read_csv(SENSOR_INTERP_FILE, parse_dates=["timestamp"])
    return df


def load_features_interp() -> pd.DataFrame:
    """Load interpolated feature table."""
    df = pd.read_csv(FEATURES_INTERP_FILE)
    return df


# -- Thermal as-is ------------------------------------------------------------

def get_thermal_asis_data() -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) for thermal classification as-is approach.

    Uses df_features.csv which has 234 rows with engineered features.
    Drops rows with missing indoor_temp or indoor_rh.
    """
    df = load_df_features()
    feature_cols = ["indoor_temp", "indoor_rh", "outdoor_temp",
                    "hour", "day_of_week", "season_code"]
    target_col = "thermal"

    # Drop rows with missing key features
    df = df.dropna(subset=feature_cols + [target_col])

    X = df[feature_cols].copy()
    y = df[target_col].astype(int)

    # Clip rare classes: +3 has only 1 sample, merge into +2
    y = y.clip(lower=-2, upper=2)

    return X, y


def get_thermal_asis_split() -> tuple:
    """Return stratified train/test split for thermal as-is."""
    X, y = get_thermal_asis_data()
    # Use stratified split only if all classes have >= 2 samples
    counts = y.value_counts()
    if counts.min() >= 2:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
    return X_train, X_test, y_train, y_test


# -- Thermal interpolated -----------------------------------------------------

def get_thermal_interp_data() -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) for thermal classification interpolated approach."""
    df = load_features_interp()
    feature_cols = ["indoor_temp", "indoor_rh", "outdoor_temp",
                    "hour", "day_of_week", "season_code"]
    target_col = "thermal_interp"

    df = df.dropna(subset=feature_cols + [target_col])

    X = df[feature_cols].copy()
    y = df[target_col].astype(int)

    return X, y


def get_thermal_interp_split() -> tuple:
    """Return stratified train/test split for thermal interpolated."""
    X, y = get_thermal_interp_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test


# -- Energy regression --------------------------------------------------------

def get_energy_data() -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) for energy consumption regression.

    Merges consumo_clean with outdoor temperature from sensor data
    (Exterior readings), creates time-based + lag features.
    """
    consumo = load_consumo()
    sensor = load_sensor()

    # Get outdoor temperature from Exterior sensors
    outdoor = sensor[sensor["room"] == "Exterior"][
        ["timestamp", "apartment", "temp_c"]
    ].rename(columns={"temp_c": "outdoor_temp"})
    outdoor = outdoor.groupby(["timestamp", "apartment"]).mean().reset_index()

    # Outdoor temp is 30-min, energy is hourly -- round outdoor to hour
    outdoor["timestamp"] = outdoor["timestamp"].dt.floor("h")
    outdoor = outdoor.groupby(["timestamp", "apartment"]).mean().reset_index()

    # Merge
    df = consumo.merge(outdoor, on=["timestamp", "apartment"], how="left")
    df = df.dropna(subset=["energy_wh"])

    # Time features
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month

    # Season code: 0=winter, 1=spring, 2=summer, 3=autumn
    df["season_code"] = df["month"].apply(
        lambda m: 0 if m in [12, 1, 2] else 1 if m in [3, 4, 5] else 2 if m in [6, 7, 8] else 3
    )

    # Tariff encoding
    tariff_map = {"Valle": 0, "Llano": 1, "Punta": 2}
    df["tariff_code"] = df["tariff_period"].map(tariff_map).fillna(-1)

    # Lag features (per apartment)
    df = df.sort_values(["apartment", "timestamp"])
    for apt in df["apartment"].unique():
        mask = df["apartment"] == apt
        df.loc[mask, "energy_lag_1h"] = df.loc[mask, "energy_wh"].shift(1)
        df.loc[mask, "energy_lag_24h"] = df.loc[mask, "energy_wh"].shift(24)
        df.loc[mask, "energy_rolling_24h_mean"] = (
            df.loc[mask, "energy_wh"].rolling(24, min_periods=1).mean()
        )

    feature_cols = ["hour", "day_of_week", "month", "season_code",
                    "tariff_code", "outdoor_temp",
                    "energy_lag_1h", "energy_lag_24h", "energy_rolling_24h_mean"]

    df = df.dropna(subset=feature_cols + ["energy_wh"])

    X = df[feature_cols].copy()
    y = df["energy_wh"].astype(float)

    return X, y


def get_energy_split() -> tuple:
    """Return chronological train/test split for energy regression."""
    X, y = get_energy_data()
    split_idx = int(len(X) * (1 - TEST_SIZE))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    print("=== Thermal as-is ===")
    X, y = get_thermal_asis_data()
    print(f"  X shape: {X.shape}, y shape: {y.shape}")
    print(f"  y distribution: {y.value_counts().sort_index().to_dict()}")

    print("\n=== Energy ===")
    X, y = get_energy_data()
    print(f"  X shape: {X.shape}, y shape: {y.shape}")
    print(f"  y stats: mean={y.mean():.1f}, std={y.std():.1f}")
