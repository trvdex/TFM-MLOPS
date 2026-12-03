"""Configuration loading, device resolution, and environment metadata utilities."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

REQUIRED_TOP_LEVEL_SECTIONS = (
    "experiment",
    "data",
    "model",
    "training",
    "inference",
    "telemetry",
    "tracking",
    "treatments",
)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML experiment configuration file and validate required sections."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML config in {config_path}: expected a mapping.")

    missing = [key for key in REQUIRED_TOP_LEVEL_SECTIONS if key not in cfg]
    if missing:
        raise ValueError(f"Missing required config sections in {config_path}: {missing}")

    return cfg


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve execution device ('auto', 'cpu', or 'cuda[:idx]') safely."""
    req = str(requested).strip().lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Device '{requested}' requested, but CUDA is not available in this environment."
            )
        return torch.device(req)
    if req == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device specification: '{requested}'")


def flatten_dict(
    data: dict[str, Any],
    parent_key: str = "",
    sep: str = ".",
) -> dict[str, Any]:
    """Flatten nested dictionaries for clean parameter logging in MLflow."""
    items: dict[str, Any] = {}
    for key, value in data.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else str(key)
        if isinstance(value, dict):
            items.update(flatten_dict(value, parent_key=new_key, sep=sep))
        elif isinstance(value, (list, tuple)):
            items[new_key] = str(value)
        else:
            items[new_key] = value
    return items


def _run_git_cmd(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def get_git_metadata(repo_dir: str | Path = ".") -> dict[str, Any]:
    """Capture Git commit hash, branch, and dirty flag without failing on empty repos."""
    cwd = Path(repo_dir).resolve()
    metadata: dict[str, Any] = {
        "git_commit": "unavailable",
        "git_branch": "unavailable",
        "git_dirty": "unknown",
    }

    inside = _run_git_cmd(["rev-parse", "--is-inside-work-tree"], cwd)
    if inside is None or inside.returncode != 0 or inside.stdout.strip() != "true":
        return metadata

    branch = _run_git_cmd(["symbolic-ref", "--short", "HEAD"], cwd)
    if branch and branch.returncode == 0 and branch.stdout.strip():
        metadata["git_branch"] = branch.stdout.strip()
    else:
        detached = _run_git_cmd(["rev-parse", "--abbrev-ref", "HEAD"], cwd)
        if detached and detached.returncode == 0:
            metadata["git_branch"] = detached.stdout.strip()

    commit = _run_git_cmd(["rev-parse", "HEAD"], cwd)
    if commit and commit.returncode == 0 and commit.stdout.strip():
        metadata["git_commit"] = commit.stdout.strip()
    else:
        metadata["git_commit"] = "no-commits-yet"

    status = _run_git_cmd(["status", "--porcelain"], cwd)
    if status and status.returncode == 0:
        metadata["git_dirty"] = str(bool(status.stdout.strip())).lower()

    return metadata


def get_hardware_metadata() -> dict[str, Any]:
    """Collect OS, Python, PyTorch, CPU, and GPU metadata for experiment traceability."""
    gpu_name = "none"
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    else:
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            raw_name = pynvml.nvmlDeviceGetName(handle)
            gpu_name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
            pynvml.nvmlShutdown()
        except Exception:
            gpu_name = "none"

    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": str(os.cpu_count() or "unknown"),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()).lower(),
        "gpu_name": gpu_name,
    }
