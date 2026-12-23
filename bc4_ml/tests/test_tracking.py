"""Tests for src/tracking.py — metrics, history, and registry."""

import pytest
import json
from pathlib import Path


class TestRecordMetrics:
    def test_writes_valid_json(self, tmp_metrics_dir):
        from tracking import record_metrics
        path = record_metrics(
            target="thermal",
            approach="asis",
            model_name="test_model",
            metrics={"accuracy": 0.8, "f1": 0.7},
        )
        assert path.exists()
        data = json.loads(path.read_text())
        assert data["target"] == "thermal"
        assert data["approach"] == "asis"
        assert data["model_name"] == "test_model"
        assert data["metrics"]["accuracy"] == 0.8

    def test_includes_cv_results(self, tmp_metrics_dir):
        from tracking import record_metrics
        path = record_metrics(
            target="energy",
            approach="energy",
            model_name="test_cv",
            metrics={"rmse": 80.0},
            cv_results={"mean": 82.0, "std": 5.0},
        )
        data = json.loads(path.read_text())
        assert "cv" in data
        assert data["cv"]["mean"] == 82.0


class TestTrainingHistory:
    def test_log_and_save(self, tmp_metrics_dir):
        from tracking import TrainingHistory
        history = TrainingHistory(target="thermal", approach="asis")
        history.log_epoch(epoch=1, train_loss=1.5, val_loss=1.8)
        history.log_epoch(epoch=2, train_loss=1.2, val_loss=1.4)
        json_path, csv_path = history.save()
        assert json_path.exists()
        assert csv_path.exists()
        data = json.loads(json_path.read_text())
        assert len(data) == 2
        assert data[0]["epoch"] == 1
        assert data[1]["train_loss"] == 1.2


class TestUpdateRegistry:
    def test_adds_new_entry(self, tmp_metrics_dir):
        from tracking import update_registry
        path = update_registry(
            target="thermal",
            approach="interp",
            model_name="flaml_et",
            algorithm="Extra Tree",
            file_path="models/flaml_et.joblib",
            metrics={"accuracy": 0.80},
        )
        assert path.exists()
        registry = json.loads(path.read_text())
        assert len(registry["models"]) == 1
        assert registry["models"][0]["model_name"] == "flaml_et"

    def test_replaces_existing_entry(self, tmp_metrics_dir):
        from tracking import update_registry
        update_registry(
            target="thermal",
            approach="interp",
            model_name="flaml_et",
            algorithm="Extra Tree",
            file_path="models/flaml_et.joblib",
            metrics={"accuracy": 0.80},
        )
        update_registry(
            target="thermal",
            approach="interp",
            model_name="flaml_et",
            algorithm="Extra Tree",
            file_path="models/flaml_et_v2.joblib",
            metrics={"accuracy": 0.85},
        )
        registry = json.loads((tmp_metrics_dir / "models" / "registry.json").read_text())
        assert len(registry["models"]) == 1, "Should replace, not duplicate"
        assert registry["models"][0]["metrics"]["accuracy"] == 0.85
