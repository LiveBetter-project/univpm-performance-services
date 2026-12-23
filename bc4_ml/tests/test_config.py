"""Tests for config.py — paths and constants validation."""

import pytest
import config


class TestPaths:
    def test_base_dir_exists(self):
        assert config.BASE_DIR.exists(), f"BASE_DIR does not exist: {config.BASE_DIR}"

    def test_results_dir_exists(self):
        assert config.RESULTS_DIR.exists(), "RESULTS_DIR should be created on import"

    def test_models_dir_exists(self):
        assert config.MODELS_DIR.exists()

    def test_metrics_dir_exists(self):
        assert config.METRICS_DIR.exists()

    def test_figures_dir_exists(self):
        assert config.FIGURES_DIR.exists()


class TestConstants:
    def test_random_state_is_int(self):
        assert isinstance(config.RANDOM_STATE, int)

    def test_test_size_in_range(self):
        assert 0 < config.TEST_SIZE < 1

    def test_cv_folds_positive(self):
        assert config.CV_FOLDS > 0

    def test_automl_time_budget_positive(self):
        assert config.AUTOML_TIME_BUDGET > 0

    def test_optuna_trials_positive(self):
        assert config.OPTUNA_TRIALS_HPO > 0
        assert config.OPTUNA_TRIALS_LSTM > 0

    def test_lstm_epochs_positive(self):
        assert config.LSTM_EPOCHS > 0

    def test_lstm_patience_positive(self):
        assert config.LSTM_PATIENCE > 0

    def test_apartments_list(self):
        assert len(config.APARTMENTS) == 4
        assert "v1_B" in config.APARTMENTS

    def test_thermal_range(self):
        assert config.THERMAL_RANGE[0] < config.THERMAL_RANGE[1]


class TestDevice:
    def test_get_device_returns_something(self):
        device = config.get_device()
        assert device is not None
