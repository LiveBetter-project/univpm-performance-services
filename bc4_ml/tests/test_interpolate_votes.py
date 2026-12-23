"""Tests for src/interpolate_votes.py — CDF remapping interpolation."""

import pytest
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from interpolate_votes import _compute_cdf_thresholds, _remap_to_cdf, interpolate_thermal_votes


class TestComputeCdfThresholds:
    def test_thresholds_are_monotonic(self, synthetic_votes):
        thresholds, classes = _compute_cdf_thresholds(synthetic_votes, vote_range=(-2, 3))
        assert classes == [-2, -1, 0, 1, 2, 3]
        for i in range(1, len(thresholds)):
            assert thresholds[i][0] == thresholds[i - 1][1], "Thresholds should be contiguous"
        assert thresholds[0][0] == 0.0
        assert thresholds[-1][1] == pytest.approx(1.0)

    def test_thresholds_match_proportions(self):
        votes = pd.DataFrame({
            "thermal": [0, 0, 0, 1, 1, -1],  # 50% zero, 33% one, 17% minus-one
        })
        thresholds, classes = _compute_cdf_thresholds(votes, vote_range=(-1, 1))
        assert classes == [-1, 0, 1]
        assert thresholds[0][1] == pytest.approx(1 / 6, abs=0.01)  # -1: 1/6
        assert thresholds[1][1] == pytest.approx(4 / 6, abs=0.01)  # 0: 3/6 cumulative
        assert thresholds[2][1] == pytest.approx(1.0)               # 1: 6/6


class TestRemapToCdf:
    def test_uniform_distribution_maps_evenly(self):
        thresholds = [(0.0, 0.2), (0.2, 0.5), (0.5, 1.0)]
        classes = [-1, 0, 1]
        values = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        result = _remap_to_cdf(values, thresholds, classes)
        assert set(result).issubset({-1, 0, 1})

    def test_extreme_values_assigned_correctly(self):
        thresholds = [(0.0, 0.3), (0.3, 0.7), (0.7, 1.0)]
        classes = [-1, 0, 1]
        values = np.array([0.0, 0.5, 0.9])
        result = _remap_to_cdf(values, thresholds, classes)
        # rank pct for 3 values: 0.333, 0.667, 1.0
        assert result[0] == 0   # 0.333 in [0.3, 0.7) -> class 0
        assert result[1] == 0   # 0.667 in [0.3, 0.7) -> class 0
        assert result[2] == 1   # 1.0 -> fallback to last class

    def test_preserves_distribution_proportions(self):
        """CDF remap should produce class proportions matching the thresholds."""
        thresholds = [(0.0, 0.1), (0.1, 0.5), (0.5, 1.0)]
        classes = [-1, 0, 1]
        rng = np.random.RandomState(42)
        values = rng.uniform(0, 10, 10000)
        result = _remap_to_cdf(values, thresholds, classes)
        counts = pd.Series(result).value_counts(normalize=True).reindex(classes, fill_value=0)
        assert counts[-1] == pytest.approx(0.1, abs=0.02)
        assert counts[0] == pytest.approx(0.4, abs=0.02)
        assert counts[1] == pytest.approx(0.5, abs=0.02)


class TestInterpolateThermalVotes:
    def test_adds_thermal_continuous_column(self, synthetic_sensor, synthetic_votes):
        result = interpolate_thermal_votes(synthetic_sensor, synthetic_votes)
        assert "thermal_continuous" in result.columns

    def test_does_not_mutate_input(self, synthetic_sensor, synthetic_votes):
        original_cols = list(synthetic_sensor.columns)
        _ = interpolate_thermal_votes(synthetic_sensor, synthetic_votes)
        assert list(synthetic_sensor.columns) == original_cols

    def test_interpolated_values_in_range(self, synthetic_sensor, synthetic_votes):
        result = interpolate_thermal_votes(synthetic_sensor, synthetic_votes)
        valid = result["thermal_continuous"].dropna()
        assert valid.between(-3, 3).all(), "Interpolated values should be within vote range"
