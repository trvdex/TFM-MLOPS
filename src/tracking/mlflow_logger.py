"""Local MLflow experiment tracking with Windows-safe file:// URIs and Git traceability."""

from __future__ import annotations

import json
import math
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import mlflow
import torch
import torch.nn as nn

from src.utils.config import flatten_dict, get_git_metadata, get_hardware_metadata


class MLflowTracker:
    """Wrapper around local MLflow tracking store."""

    def __init__(
        self,
        tracking_dir: str | Path = "mlruns",
        experiment_name: str = "tfm_green_ai",
        repo_dir: str | Path = ".",
    ) -> None:
        self.tracking_path = Path(tracking_dir).resolve()
        self.tracking_path.mkdir(parents=True, exist_ok=True)
        self.db_path = self.tracking_path / "mlflow.db"
        self.artifact_root = (self.tracking_path / "artifacts").resolve()
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        self.tracking_uri = f"sqlite:///{self.db_path.as_posix()}"
        self.experiment_name = experiment_name
        self.repo_dir = Path(repo_dir).resolve()

        mlflow.set_tracking_uri(self.tracking_uri)
        if mlflow.get_experiment_by_name(self.experiment_name) is None:
            mlflow.create_experiment(
                self.experiment_name,
                artifact_location=self.artifact_root.as_uri(),
            )
        mlflow.set_experiment(self.experiment_name)

    @contextmanager
    def start_run(
        self,
        run_name: str,
        tags: dict[str, Any] | None = None,
    ) -> Iterator[mlflow.ActiveRun]:
        """Start an MLflow run pre-populated with Git and hardware traceability tags."""
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        combined_tags: dict[str, str] = {}
        for k, v in get_git_metadata(self.repo_dir).items():
            combined_tags[k] = str(v)
        for k, v in get_hardware_metadata().items():
            combined_tags[f"hw.{k}"] = str(v)
        if tags:
            for k, v in tags.items():
                combined_tags[str(k)] = str(v)

        with mlflow.start_run(run_name=run_name, tags=combined_tags) as run:
            yield run

    def log_params(self, params: dict[str, Any]) -> None:
        """Log flattened parameters safely (truncating overlong strings to MLflow limits)."""
        flat = flatten_dict(params)
        clean: dict[str, str | int | float | bool] = {}
        for k, v in flat.items():
            if v is None:
                clean[k] = "null"
            elif isinstance(v, (bool, int, float)):
                clean[k] = v
            else:
                clean[k] = str(v)[:450]
        if clean:
            mlflow.log_params(clean)

    def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Log finite numeric metrics to the active MLflow run."""
        clean: dict[str, float] = {}
        for k, v in metrics.items():
            if isinstance(v, bool) or v is None:
                continue
            if isinstance(v, (int, float)):
                val = float(v)
                if math.isfinite(val):
                    clean[k] = val
        if clean:
            mlflow.log_metrics(clean, step=step)

    def log_dict_artifact(self, payload: dict[str, Any], filename: str) -> None:
        """Persist a JSON summary artifact inside the active MLflow run."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = Path(tmp_dir) / filename
            file_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
            mlflow.log_artifact(str(file_path))

    def log_file_artifact(self, path: str | Path) -> None:
        """Log an existing file (e.g., YAML config) as an MLflow artifact."""
        file_path = Path(path)
        if file_path.is_file():
            mlflow.log_artifact(str(file_path))

    def log_model_state_dict(self, model: nn.Module, filename: str = "model_state.pt") -> None:
        """Serialize model state_dict as an MLflow artifact."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / filename
            torch.save(model.state_dict(), model_path)
            mlflow.log_artifact(str(model_path), artifact_path="model")
