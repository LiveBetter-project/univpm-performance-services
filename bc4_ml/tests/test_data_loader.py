"""Tests for src/data_loader.py — data loading and splitting."""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch


class TestThermalAsisData:
    @patch("data_loader.load_df_features")
    def test_returns_correct_shapes(self, mock_load, synthetic_features):
        mock_load.return_value = synthetic_features
        from data_loader import get_thermal_asis_data
        X, y = get_thermal_asis_data()
        assert X.shape[1] == 6
        assert len(X) == len(y)

    @patch("data_loader.load_df_features")
    def test_clips_plus3_class(self, mock_load):
        df = pd.DataFrame({
            "indoor_temp": [20.0] * 10,
            "indoor_rh": [50.0] * 10,
            "outdoor_temp": [15.0] * 10,
            "hour": [12] * 10,
            "day_of_week": [1] * 10,
            "season_code": [0] * 10,
            "thermal": [-2, -1, 0, 1, 2, 3, -2, -1, 0, 1],
        })
        mock_load.return_value = df
        from data_loader import get_thermal_asis_data
        _, y = get_thermal_asis_data()
        assert y.max() == 2, "+3 should be clipped to +2"
        assert y.min() == -2

    @patch("data_loader.load_df_features")
    def test_drops_missing_features(self, mock_load):
        df = pd.DataFrame({
            "indoor_temp": [20.0, None, 22.0],
            "indoor_rh": [50.0, 55.0, 60.0],
            "outdoor_temp": [15.0, 16.0, 17.0],
            "hour": [12, 13, 14],
            "day_of_week": [1, 2, 3],
            "season_code": [0, 0, 1],
            "thermal": [0, 1, -1],
        })
        mock_load.return_value = df
        from data_loader import get_thermal_asis_data
        X, y = get_thermal_asis_data()
        assert len(X) == 2, "Row with NaN indoor_temp should be dropped"


class TestThermalAsisSplit:
    @patch("data_loader.load_df_features")
    def test_split_proportions(self, mock_load, synthetic_features):
        mock_load.return_value = synthetic_features
        from data_loader import get_thermal_asis_split
        X_train, X_test, y_train, y_test = get_thermal_asis_split()
        assert len(X_test) / (len(X_train) + len(X_test)) == pytest.approx(0.30, abs=0.05)

    @patch("data_loader.load_df_features")
    def test_fallback_non_stratified(self, mock_load):
        """When min class has 1 sample, should fall back to non-stratified split."""
        df = pd.DataFrame({
            "indoor_temp": [20.0] * 10,
            "indoor_rh": [50.0] * 10,
            "outdoor_temp": [15.0] * 10,
            "hour": [12] * 10,
            "day_of_week": [1] * 10,
            "season_code": [0] * 10,
            "thermal": [0, 0, 0, 0, 0, 0, 0, 0, 0, -2],  # -2 has only 1 sample
        })
        mock_load.return_value = df
        from data_loader import get_thermal_asis_split
        X_train, X_test, y_train, y_test = get_thermal_asis_split()
        assert len(X_train) + len(X_test) == 10


class TestThermalInterpData:
    @patch("data_loader.load_features_interp")
    def test_returns_correct_shapes(self, mock_load, synthetic_features_interp):
        mock_load.return_value = synthetic_features_interp
        from data_loader import get_thermal_interp_data
        X, y = get_thermal_interp_data()
        assert X.shape[1] == 6
        assert len(X) == len(y)
        assert set(y.unique()).issubset({-2, -1, 0, 1, 2, 3})

    @patch("data_loader.load_features_interp")
    def test_target_column_is_thermal_interp(self, mock_load, synthetic_features_interp):
        mock_load.return_value = synthetic_features_interp
        from data_loader import get_thermal_interp_data
        _, y = get_thermal_interp_data()
        assert y.name == "thermal_interp"
