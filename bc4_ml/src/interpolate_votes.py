"""CDF-based remapping interpolation of thermal votes to sensor timestamps.

For each apartment+room pair, performs continuous linear interpolation,
then remaps values to ordinal classes using original CDF thresholds.
This preserves the original vote distribution proportions.

Outputs:
  - data/interpolated/sensor_with_votes_interp.csv
  - data/interpolated/df_features_interp.csv
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd

from config import (
    SENSOR_FILE, VOTES_FILE,
    SENSOR_INTERP_FILE, FEATURES_INTERP_FILE,
    THERMAL_RANGE,
)
from data_loader import load_sensor, load_votes


def _compute_cdf_thresholds(votes_df: pd.DataFrame, vote_range=(-2, 3)):
    """Compute CDF thresholds from original vote proportions.

    Returns list of (low, high) percentile ranges per class.
    """
    classes = list(range(vote_range[0], vote_range[1] + 1))
    counts = votes_df["thermal"].value_counts().reindex(classes, fill_value=0)
    props = counts / counts.sum()
    cumprops = props.cumsum()

    thresholds = []
    prev = 0.0
    for cls in classes:
        high = float(cumprops[cls])
        thresholds.append((prev, high))
        prev = high

    return thresholds, classes


def _remap_to_cdf(continuous_values: np.ndarray, thresholds, classes):
    """Map continuous values to ordinal classes via percentile rank -> CDF thresholds."""
    percentile_ranks = pd.Series(continuous_values).rank(pct=True).values
    result = np.zeros(len(percentile_ranks), dtype=int)
    for i, r in enumerate(percentile_ranks):
        assigned = False
        for j, (low, high) in enumerate(thresholds):
            if low <= r < high:
                result[i] = classes[j]
                assigned = True
                break
        if not assigned:
            result[i] = classes[-1]
    return result


def interpolate_thermal_votes(sensor_df: pd.DataFrame,
                              votes_df: pd.DataFrame) -> pd.DataFrame:
    """Interpolate thermal votes using continuous linear interpolation.

    CDF remapping is applied later in build_features_interp after hourly aggregation.

    Args:
        sensor_df: sensor_clean.csv loaded as DataFrame
        votes_df: votes_bc4.csv loaded as DataFrame

    Returns:
        sensor_df with an added 'thermal_continuous' column.
    """
    sensor_df = sensor_df.copy()
    sensor_df["thermal_continuous"] = np.nan

    # Get apartment+room combos present in votes
    vote_combos = votes_df[["apartment", "room"]].drop_duplicates().values

    for apt, room in vote_combos:
        sensor_mask = (sensor_df["apartment"] == apt) & (sensor_df["room"] == room)
        sensor_subset = sensor_df[sensor_mask].copy()
        if sensor_subset.empty:
            continue

        vote_mask = (votes_df["apartment"] == apt) & (votes_df["room"] == room)
        vote_subset = votes_df[vote_mask].sort_values("created_at")
        if vote_subset.empty:
            continue

        sensor_ts = sensor_subset["timestamp"].astype(np.int64).values / 1e9
        vote_ts = vote_subset["created_at"].astype(np.int64).values / 1e9
        vote_thermal = vote_subset["thermal"].astype(float).values

        # Continuous linear interpolation (no rounding)
        interp_values = np.interp(sensor_ts, vote_ts, vote_thermal)
        sensor_df.loc[sensor_mask, "thermal_continuous"] = interp_values

    return sensor_df


def build_features_interp(sensor_interp_df: pd.DataFrame,
                          votes_df: pd.DataFrame = None) -> pd.DataFrame:
    """Build a feature table from interpolated sensor data.

    Aggregates to hourly features per apartment+room, applies CDF remapping
    on the hourly continuous values, adds time-based features and outdoor temperature.
    """
    df = sensor_interp_df.copy()

    # Get outdoor temperature from Exterior sensors (before filtering)
    outdoor = df[df["room"] == "Exterior"][["timestamp", "apartment", "temp_c"]].copy()
    outdoor = outdoor.rename(columns={"temp_c": "outdoor_temp"})
    outdoor["timestamp"] = outdoor["timestamp"].dt.floor("h")
    outdoor = outdoor.groupby(["timestamp", "apartment"])["outdoor_temp"].mean().reset_index()

    # Filter to indoor rooms only and drop missing thermal_continuous
    indoor_rooms = ["Bedroom", "Office", "Living Room", "Kitchen"]
    df = df[df["room"].isin(indoor_rooms)]
    df = df.dropna(subset=["thermal_continuous"])

    # Aggregate to hourly (mean of continuous values)
    df["timestamp_hour"] = df["timestamp"].dt.floor("h")
    hourly = df.groupby(["timestamp_hour", "apartment", "room"]).agg(
        indoor_temp=("temp_c", "mean"),
        indoor_rh=("rh_pct", "mean"),
        thermal_continuous=("thermal_continuous", "mean"),
    ).reset_index()

    # CDF remapping on hourly aggregated continuous values
    if votes_df is not None:
        vote_range = (-2, 3)
        thresholds, classes = _compute_cdf_thresholds(votes_df, vote_range)
        print(f"  CDF thresholds: {dict(zip(classes, [(round(l,4), round(h,4)) for l, h in thresholds]))}")
        hourly["thermal_interp"] = _remap_to_cdf(
            hourly["thermal_continuous"].values, thresholds, classes
        )
    else:
        hourly["thermal_interp"] = hourly["thermal_continuous"].round().astype(int)

    # Merge outdoor temperature
    hourly = hourly.merge(
        outdoor, left_on=["timestamp_hour", "apartment"],
        right_on=["timestamp", "apartment"], how="left"
    )
    hourly["outdoor_temp"] = hourly["outdoor_temp"].fillna(hourly["indoor_temp"])

    # Time features
    hourly["hour"] = hourly["timestamp_hour"].dt.hour
    hourly["day_of_week"] = hourly["timestamp_hour"].dt.dayofweek
    hourly["month"] = hourly["timestamp_hour"].dt.month
    hourly["season_code"] = hourly["month"].apply(
        lambda m: 0 if m in [12, 1, 2] else 1 if m in [3, 4, 5]
        else 2 if m in [6, 7, 8] else 3
    )

    # Drop rows with missing indoor_temp or indoor_rh
    hourly = hourly.dropna(subset=["indoor_temp", "indoor_rh", "thermal_interp"])

    # Rename for consistency
    hourly = hourly.rename(columns={"timestamp_hour": "timestamp"})

    return hourly


def run_interpolation():
    """Full interpolation pipeline: load, interpolate, build features, save."""
    print("Loading sensor and votes data...")
    sensor_df = load_sensor()
    votes_df = load_votes()
    print(f"  Sensor: {len(sensor_df)} rows")
    print(f"  Votes: {len(votes_df)} rows")

    print("Interpolating thermal votes (continuous)...")
    sensor_interp = interpolate_thermal_votes(sensor_df, votes_df)
    print(f"  Interpolated sensor: {len(sensor_interp)} rows")
    print(f"  With thermal_continuous: {sensor_interp['thermal_continuous'].notna().sum()} rows")

    print(f"Saving -> {SENSOR_INTERP_FILE.name}")
    sensor_interp.to_csv(SENSOR_INTERP_FILE, index=False)

    print("Building feature table (CDF remap on hourly aggregated)...")
    features = build_features_interp(sensor_interp, votes_df)
    print(f"  Features: {len(features)} rows, {len(features.columns)} columns")

    print(f"Saving -> {FEATURES_INTERP_FILE.name}")
    features.to_csv(FEATURES_INTERP_FILE, index=False)

    print("\nInterpolation complete!")
    print(f"  Thermal distribution: {features['thermal_interp'].value_counts().sort_index().to_dict()}")
    return features


if __name__ == "__main__":
    run_interpolation()
