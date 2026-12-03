"""Tests for dual energy telemetry and local MLflow tracking."""

from __future__ import annotations

import math
from pathlib import Path

import mlflow
import torch

from src.telemetry.energy_monitor import EnergyMonitor
from src.tracking.mlflow_logger import MLflowTracker


def test_energy_monitor_fixed_carbon_intensity() -> None:
    i_red = 150.0
    monitor = EnergyMonitor(
        stage="unit_test_matmul",
        carbon_intensity_g_per_kwh=i_red,
        enable_codecarbon=True,
        enable_pyjoules=True,
        enable_nvml=True,
    )
    with monitor:
        a = torch.randn(256, 256)
        b = torch.randn(256, 256)
        for _ in range(30):
            _ = a @ b

    meas = monitor.measurement
    assert meas is not None
    assert meas.duration_s > 0.0
    assert meas.energy_j >= 0.0
    assert meas.energy_wh >= 0.0
    assert math.isclose(meas.co2e_g, meas.energy_kwh * i_red, rel_tol=1e-9, abs_tol=1e-12)


def test_mlflow_tracker_logs_run_and_artifacts(tmp_path: Path) -> None:
    mlruns_dir = tmp_path / "mlruns"
    tracker = MLflowTracker(
        tracking_dir=mlruns_dir,
        experiment_name="pytest_mlflow_exp",
    )
    with tracker.start_run("test_run", tags={"treatment_name": "baseline_fp32"}) as active:
        tracker.log_params({"model": {"arch": "resnet18"}, "seed": 42})
        tracker.log_metrics({"top1_accuracy": 88.5, "energy_per_1000_inferences_j": 12.3})
        tracker.log_dict_artifact({"ok": True}, "summary.json")
        run_id = active.info.run_id

    mlflow.set_tracking_uri(tracker.tracking_uri)
    run = mlflow.get_run(run_id)
    assert run.data.metrics["top1_accuracy"] == 88.5
    assert run.data.params["model.arch"] == "resnet18"
    assert "git_commit" in run.data.tags
