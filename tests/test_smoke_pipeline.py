"""End-to-end offline integration smoke test covering all 7 treatment types."""

from __future__ import annotations

from pathlib import Path

import mlflow

from src.pipeline.runner import run_experiment_suite


def test_end_to_end_smoke_pipeline(tmp_path: Path) -> None:
    mlruns_dir = tmp_path / "mlruns"
    output_dir = tmp_path / "outputs"

    cfg = {
        "experiment": {
            "name": "pytest_smoke",
            "device": "cpu",
            "seeds": [42],
            "deterministic_algorithms": True,
            "output_dir": str(output_dir),
        },
        "data": {
            "dataset": "cifar10",
            "num_classes": 10,
            "batch_size": 16,
            "eval_batch_size": 16,
            "num_workers": 0,
            "use_synthetic": True,
            "train_subset_size": 32,
            "val_subset_size": 16,
            "test_subset_size": 32,
            "calibration_subset_size": 32,
        },
        "model": {"arch": "resnet18"},
        "training": {
            "epochs": 1,
            "lr": 0.05,
            "momentum": 0.9,
            "weight_decay": 0.0005,
            "finetune_epochs": 1,
            "finetune_lr": 0.01,
        },
        "inference": {"warmup_batches": 1, "target_samples": 32},
        "telemetry": {
            "carbon_intensity_g_per_kwh": 150.0,
            "country_iso_code": "ESP",
            "enable_codecarbon": True,
            "enable_pyjoules": True,
            "enable_nvml": True,
            "nvml_poll_interval_s": 0.05,
            "cooldown_seconds": 0.0,
        },
        "tracking": {
            "tracking_dir": str(mlruns_dir),
            "experiment_name": "pytest_smoke_exp",
            "save_model_artifact": False,
        },
        "treatments": [
            {"name": "baseline_fp32", "type": "baseline_fp32"},
            {"name": "baseline_fp32_cpu", "type": "baseline_fp32_cpu"},
            {"name": "prune_unstructured_l1_30", "type": "pruning_unstructured_l1", "amount": 0.3, "finetune_epochs": 1},
            {"name": "prune_structured_l2_30", "type": "pruning_structured_filters", "amount": 0.3, "min_channels": 8, "finetune_epochs": 1},
            {"name": "quant_fp16", "type": "quantization_fp16"},
            {"name": "hybrid_prune50_fp16", "type": "hybrid_pruning_quantization", "amount": 0.5, "min_channels": 8, "finetune_epochs": 1, "quantization": "fp16"},
            {"name": "quant_int8_dynamic", "type": "quantization_int8_dynamic"},
            {"name": "quant_int8_static", "type": "quantization_int8_static", "max_calibration_batches": 2},
            {
                "name": "hybrid_prune30_int8_static",
                "type": "hybrid_pruning_quantization",
                "amount": 0.3,
                "min_channels": 8,
                "finetune_epochs": 1,
                "quantization": "int8_static",
                "max_calibration_batches": 2,
            },
        ],
    }

    df = run_experiment_suite(cfg)
    assert len(df) == 9
    assert (output_dir / "pytest_smoke" / "summary.csv").is_file()
    assert (output_dir / "pytest_smoke" / "summary.json").is_file()
    assert (output_dir / "pytest_smoke" / "checkpoints" / "baseline_seed_42.pt").is_file()

    mlflow.set_tracking_uri(f"sqlite:///{(mlruns_dir.resolve() / 'mlflow.db').as_posix()}")
    runs = mlflow.search_runs(experiment_names=["pytest_smoke_exp"])
    assert len(runs) == 9

    # Verify resume=True skips already completed runs without duplicating MLflow runs
    cfg["experiment"]["resume"] = True
    df_resumed = run_experiment_suite(cfg)
    assert len(df_resumed) == 9
    runs_after_resume = mlflow.search_runs(experiment_names=["pytest_smoke_exp"])
    assert len(runs_after_resume) == 9
