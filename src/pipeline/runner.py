"""End-to-end automated MLOps experiment runner across seeds and treatments."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn

from src.analysis.multicriteria import build_comparison_table
from src.compression.pruning import (
    apply_structured_filter_pruning,
    apply_unstructured_l1_pruning,
)
from src.compression.quantization import (
    apply_fp16_quantization,
    apply_int8_dynamic_quantization,
    apply_int8_static_quantization,
)
from src.data.cifar10 import DataBundle, build_cifar10_dataloaders
from src.evaluation.metrics import (
    benchmark_inference,
    count_parameters,
    estimate_model_flops,
    evaluate_predictive_metrics,
    measure_disk_size_mb,
)
from src.models.resnet_cifar import build_resnet_cifar
from src.pipeline.trainer import train_epochs
from src.telemetry.energy_monitor import EnergyMonitor, wait_for_thermal_cooldown
from src.tracking.mlflow_logger import MLflowTracker
from src.utils.config import resolve_device
from src.utils.seed import set_deterministic_seed


def _build_monitor_for_transform(stage: str, telemetry_cfg: dict[str, Any], sync_cuda: bool) -> EnergyMonitor:
    return EnergyMonitor(
        stage=stage,
        carbon_intensity_g_per_kwh=float(telemetry_cfg.get("carbon_intensity_g_per_kwh", 150.0)),
        country_iso_code=str(telemetry_cfg.get("country_iso_code", "ESP")),
        enable_codecarbon=bool(telemetry_cfg.get("enable_codecarbon", True)),
        enable_pyjoules=bool(telemetry_cfg.get("enable_pyjoules", True)),
        enable_nvml=bool(telemetry_cfg.get("enable_nvml", True)),
        nvml_poll_interval_s=float(telemetry_cfg.get("nvml_poll_interval_s", 0.05)),
        sync_cuda=sync_cuda,
    )


def _apply_quantization_variant(
    model: nn.Module,
    quant_kind: str,
    target_device: torch.device,
    data_bundle: DataBundle,
    telemetry_cfg: dict[str, Any],
    max_cal_batches: int | None = None,
) -> tuple[nn.Module, dict[str, Any], float]:
    """Apply a quantization scheme and measure its transformation/calibration energy (J)."""
    sync_cuda = target_device.type == "cuda" and torch.cuda.is_available()
    with _build_monitor_for_transform(f"quantize_{quant_kind}", telemetry_cfg, sync_cuda) as mon:
        if quant_kind == "fp16":
            q_model, q_meta = apply_fp16_quantization(model, target_device=target_device)
        elif quant_kind == "int8_dynamic":
            q_model, q_meta = apply_int8_dynamic_quantization(model)
        elif quant_kind == "int8_static":
            q_model, q_meta = apply_int8_static_quantization(
                model,
                calibration_loader=data_bundle.calibration_loader,
                max_calibration_batches=max_cal_batches,
            )
        else:
            raise ValueError(f"Unsupported quantization kind: '{quant_kind}'")

    meas = mon.measurement
    opt_energy_j = meas.energy_j if meas is not None else 0.0
    return q_model, q_meta, opt_energy_j


def _evaluate_and_record(
    model: nn.Module,
    treatment_cfg: dict[str, Any],
    seed: int,
    eval_device: torch.device,
    data_bundle: DataBundle,
    config: dict[str, Any],
    train_stats: dict[str, Any],
    optimization_energy_j: float,
    optimization_co2e_g: float,
    extra_meta: dict[str, Any],
    tracker: MLflowTracker,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate all Table 6 metrics for a model variant and log them to MLflow."""
    t_name = str(treatment_cfg["name"])
    t_type = str(treatment_cfg["type"])
    fp16_mode = extra_meta.get("fp16_mode")
    force_fp16_storage = bool(extra_meta.get("force_fp16_storage", False))

    inf_cfg = config["inference"]
    tel_cfg = config["telemetry"]
    trk_cfg = config["tracking"]

    param_stats = count_parameters(model)
    disk_mb = measure_disk_size_mb(model, force_fp16_storage=force_fp16_storage)
    flops_stats = estimate_model_flops(
        model, input_shape=(1, 3, 32, 32), device=eval_device, fp16_mode=fp16_mode
    )
    pred_stats = evaluate_predictive_metrics(
        model, data_bundle.test_loader, device=eval_device, fp16_mode=fp16_mode
    )
    inf_stats = benchmark_inference(
        model=model,
        loader=data_bundle.test_loader,
        device=eval_device,
        telemetry_cfg=tel_cfg,
        warmup_batches=int(inf_cfg.get("warmup_batches", 2)),
        target_samples=int(inf_cfg.get("target_samples", 1000)),
        fp16_mode=fp16_mode,
    )

    record: dict[str, Any] = {
        "experiment_name": config["experiment"]["name"],
        "seed": seed,
        "treatment_name": t_name,
        "treatment_type": t_type,
        "arch": config["model"]["arch"],
        "eval_device": str(eval_device),
        "fp16_mode": fp16_mode or "none",
        # Predictive quality
        "top1_accuracy": pred_stats["top1_accuracy"],
        "macro_f1": pred_stats["macro_f1"],
        "test_loss": pred_stats["test_loss"],
        # Spatial & theoretical complexity
        "disk_size_mb": disk_mb,
        "total_params": param_stats["total_params"],
        "nonzero_params": param_stats["nonzero_params"],
        "sparsity_pct": param_stats["sparsity_pct"],
        "macs": flops_stats["macs"],
        "flops": flops_stats["flops"],
        "gflops": flops_stats["gflops"],
        # Training / fine-tuning / optimization costs
        "train_epochs": int(train_stats.get("epochs_completed", 0)),
        "train_time_s": float(train_stats.get("total_time_s", 0.0)),
        "train_energy_j": float(train_stats.get("total_energy_j", 0.0)),
        "train_energy_wh": float(train_stats.get("total_energy_wh", 0.0)),
        "train_co2e_g": float(train_stats.get("total_co2e_g", 0.0)),
        "mean_epoch_energy_wh": float(train_stats.get("mean_epoch_energy_wh", 0.0)),
        "mean_epoch_time_s": float(train_stats.get("mean_epoch_time_s", 0.0)),
        "optimization_energy_j": float(optimization_energy_j),
        "optimization_co2e_g": float(optimization_co2e_g),
        # Inference efficiency, energy & carbon
        **inf_stats,
    }

    run_name = f"{t_name}_seed_{seed}"
    with tracker.start_run(
        run_name=run_name,
        tags={
            "treatment_name": t_name,
            "treatment_type": t_type,
            "seed": seed,
            "arch": config["model"]["arch"],
            "eval_device": str(eval_device),
        },
    ):
        tracker.log_params(
            {
                "experiment": config["experiment"],
                "data": config["data"],
                "model": config["model"],
                "training": config["training"],
                "inference": config["inference"],
                "telemetry": config["telemetry"],
                "treatment": treatment_cfg,
                "extra": extra_meta,
                "seed": seed,
            }
        )
        tracker.log_metrics(record)
        tracker.log_dict_artifact(record, f"{run_name}_summary.json")
        if config_path is not None:
            tracker.log_file_artifact(config_path)
        if bool(trk_cfg.get("save_model_artifact", False)):
            tracker.log_model_state_dict(model, filename=f"{run_name}.pt")

    return record


def _persist_summary(
    records: list[dict[str, Any]],
    output_dir: Path,
) -> pd.DataFrame:
    df = build_comparison_table(records, baseline_name="baseline_fp32")
    df.to_csv(output_dir / "summary.csv", index=False)
    (output_dir / "summary.json").write_text(
        json.dumps(df.to_dict(orient="records"), indent=2, default=str),
        encoding="utf-8",
    )
    return df


def run_experiment_suite(
    config: dict[str, Any],
    config_path: str | Path | None = None,
) -> pd.DataFrame:
    """Execute the full configured experiment matrix across seeds and treatments."""
    exp_cfg = config["experiment"]
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]
    tel_cfg = config["telemetry"]
    trk_cfg = config["tracking"]

    device = resolve_device(exp_cfg.get("device", "auto"))
    seeds = [int(s) for s in exp_cfg.get("seeds", [42])]
    treatments: list[dict[str, Any]] = list(config["treatments"])
    resume = bool(exp_cfg.get("resume", False))

    output_dir = Path(exp_cfg.get("output_dir", "outputs")) / str(exp_cfg["name"])
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tracker = MLflowTracker(
        tracking_dir=trk_cfg.get("tracking_dir", "mlruns"),
        experiment_name=str(trk_cfg.get("experiment_name", exp_cfg["name"])),
    )

    carbon_intensity = float(tel_cfg.get("carbon_intensity_g_per_kwh", 150.0))
    cooldown_s = float(tel_cfg.get("cooldown_seconds", 0.0))
    target_temp = tel_cfg.get("target_gpu_temp_c")
    max_wait_s = float(tel_cfg.get("max_cooldown_wait_s", 180.0))
    sync_cuda = device.type == "cuda" and torch.cuda.is_available()

    records: list[dict[str, Any]] = []
    completed_keys: set[tuple[int, str]] = set()
    summary_json_path = output_dir / "summary.json"
    if resume and summary_json_path.is_file():
        loaded = json.loads(summary_json_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            for row in loaded:
                if "seed" in row and "treatment_name" in row:
                    records.append(row)
                    completed_keys.add((int(row["seed"]), str(row["treatment_name"])))
            print(
                f"[resume] Loaded {len(records)} completed runs from {summary_json_path}",
                flush=True,
            )

    for seed in seeds:
        pending_for_seed = [
            t for t in treatments if (seed, str(t["name"])) not in completed_keys
        ]
        if not pending_for_seed:
            print(f"[seed={seed}] All {len(treatments)} treatments already completed; skipping.", flush=True)
            continue

        print(f"\n=== Seed {seed} | device={device} | pending={len(pending_for_seed)}/{len(treatments)} ===", flush=True)
        set_deterministic_seed(
            seed,
            deterministic_algorithms=bool(exp_cfg.get("deterministic_algorithms", True)),
        )
        data_bundle = build_cifar10_dataloaders(
            data_cfg=data_cfg,
            seed=seed,
            pin_memory=(device.type == "cuda"),
        )

        # Establish or restore the single trained baseline model per seed for ceteris paribus comparison
        baseline_ckpt_path = ckpt_dir / f"baseline_seed_{seed}.pt"
        baseline_stats_path = ckpt_dir / f"baseline_train_stats_seed_{seed}.json"
        baseline_model = build_resnet_cifar(
            arch=str(model_cfg.get("arch", "resnet18")),
            num_classes=int(data_cfg.get("num_classes", 10)),
        )

        if resume and baseline_ckpt_path.is_file() and baseline_stats_path.is_file():
            state_dict = torch.load(baseline_ckpt_path, map_location="cpu", weights_only=True)
            baseline_model.load_state_dict(state_dict)
            baseline_model = baseline_model.to(device)
            baseline_train_stats = json.loads(baseline_stats_path.read_text(encoding="utf-8"))
            print(f"[seed={seed}] Loaded cached baseline checkpoint from {baseline_ckpt_path}", flush=True)
        else:
            baseline_train_stats = train_epochs(
                model=baseline_model,
                train_loader=data_bundle.train_loader,
                val_loader=data_bundle.val_loader,
                device=device,
                epochs=int(train_cfg.get("epochs", 1)),
                lr=float(train_cfg.get("lr", 0.05)),
                momentum=float(train_cfg.get("momentum", 0.9)),
                weight_decay=float(train_cfg.get("weight_decay", 5e-4)),
                telemetry_cfg=tel_cfg,
                tracker=None,
                stage_prefix=f"baseline_seed_{seed}",
            )
            torch.save(baseline_model.cpu().state_dict(), baseline_ckpt_path)
            baseline_model = baseline_model.to(device)
            baseline_stats_path.write_text(
                json.dumps(baseline_train_stats, indent=2, default=str),
                encoding="utf-8",
            )

        ran_any_this_seed = False
        for treatment in treatments:
            t_name = str(treatment["name"])
            if (seed, t_name) in completed_keys:
                continue

            if ran_any_this_seed and cooldown_s > 0.0:
                print(
                    f"[cooldown] Waiting {cooldown_s:.0f}s (target_gpu_temp_c={target_temp})...",
                    flush=True,
                )
                cd_info = wait_for_thermal_cooldown(
                    cooldown_seconds=cooldown_s,
                    target_gpu_temp_c=float(target_temp) if target_temp is not None else None,
                    max_wait_seconds=max_wait_s,
                )
                print(
                    f"[cooldown] Done in {cd_info['waited_s']:.1f}s (gpu_temp={cd_info['final_gpu_temp_c']} C)",
                    flush=True,
                )

            print(f"--- [seed={seed}] Running treatment: {t_name} ---", flush=True)
            t_type = str(treatment["type"]).strip().lower()
            extra_meta: dict[str, Any] = {}
            eval_device = device
            opt_energy_j = 0.0

            if t_type == "baseline_fp32":
                variant_model = copy.deepcopy(baseline_model).to(device)
                variant_train_stats = baseline_train_stats
                opt_energy_j = 0.0

            elif t_type == "baseline_fp32_cpu":
                variant_model = copy.deepcopy(baseline_model).cpu()
                eval_device = torch.device("cpu")
                variant_train_stats = baseline_train_stats
                opt_energy_j = 0.0

            elif t_type == "pruning_unstructured_l1":
                amount = float(treatment.get("amount", 0.3))
                finetune_epochs = int(
                    treatment.get("finetune_epochs", train_cfg.get("finetune_epochs", 0))
                )
                with _build_monitor_for_transform("prune_unstructured_l1", tel_cfg, sync_cuda) as mon:
                    variant_model, p_meta = apply_unstructured_l1_pruning(
                        baseline_model, amount=amount, make_permanent=True
                    )
                extra_meta.update(p_meta)
                opt_energy_j += mon.measurement.energy_j if mon.measurement else 0.0

                if finetune_epochs > 0:
                    ft_stats = train_epochs(
                        model=variant_model,
                        train_loader=data_bundle.train_loader,
                        val_loader=data_bundle.val_loader,
                        device=device,
                        epochs=finetune_epochs,
                        lr=float(treatment.get("finetune_lr", train_cfg.get("finetune_lr", 0.01))),
                        momentum=float(train_cfg.get("momentum", 0.9)),
                        weight_decay=float(train_cfg.get("weight_decay", 5e-4)),
                        telemetry_cfg=tel_cfg,
                        stage_prefix="finetune_unstructured",
                    )
                    # Re-apply mask after fine-tuning to preserve exact target sparsity
                    variant_model, _ = apply_unstructured_l1_pruning(
                        variant_model, amount=amount, make_permanent=True
                    )
                    variant_train_stats = ft_stats
                    opt_energy_j += float(ft_stats["total_energy_j"])
                else:
                    variant_train_stats = {"epochs_completed": 0, "total_time_s": 0.0, "total_energy_j": 0.0, "total_energy_wh": 0.0, "total_co2e_g": 0.0}

            elif t_type == "pruning_structured_filters":
                amount = float(treatment.get("amount", 0.3))
                min_channels = int(treatment.get("min_channels", 8))
                finetune_epochs = int(
                    treatment.get("finetune_epochs", train_cfg.get("finetune_epochs", 1))
                )
                with _build_monitor_for_transform("prune_structured", tel_cfg, sync_cuda) as mon:
                    variant_model, p_meta = apply_structured_filter_pruning(
                        baseline_model,
                        amount=amount,
                        min_channels=min_channels,
                        physical_compaction=True,
                    )
                extra_meta.update(p_meta)
                opt_energy_j += mon.measurement.energy_j if mon.measurement else 0.0

                if finetune_epochs > 0:
                    ft_stats = train_epochs(
                        model=variant_model,
                        train_loader=data_bundle.train_loader,
                        val_loader=data_bundle.val_loader,
                        device=device,
                        epochs=finetune_epochs,
                        lr=float(treatment.get("finetune_lr", train_cfg.get("finetune_lr", 0.01))),
                        momentum=float(train_cfg.get("momentum", 0.9)),
                        weight_decay=float(train_cfg.get("weight_decay", 5e-4)),
                        telemetry_cfg=tel_cfg,
                        stage_prefix="finetune_structured",
                    )
                    variant_train_stats = ft_stats
                    opt_energy_j += float(ft_stats["total_energy_j"])
                else:
                    variant_train_stats = {"epochs_completed": 0, "total_time_s": 0.0, "total_energy_j": 0.0, "total_energy_wh": 0.0, "total_co2e_g": 0.0}

            elif t_type == "quantization_fp16":
                variant_model, q_meta, q_j = _apply_quantization_variant(
                    baseline_model,
                    quant_kind="fp16",
                    target_device=device,
                    data_bundle=data_bundle,
                    telemetry_cfg=tel_cfg,
                )
                extra_meta.update(q_meta)
                eval_device = torch.device(q_meta["inference_device"])
                opt_energy_j = q_j
                variant_train_stats = {"epochs_completed": 0, "total_time_s": 0.0, "total_energy_j": 0.0, "total_energy_wh": 0.0, "total_co2e_g": 0.0}

            elif t_type == "quantization_int8_dynamic":
                variant_model, q_meta, q_j = _apply_quantization_variant(
                    baseline_model,
                    quant_kind="int8_dynamic",
                    target_device=device,
                    data_bundle=data_bundle,
                    telemetry_cfg=tel_cfg,
                )
                extra_meta.update(q_meta)
                eval_device = torch.device(q_meta["inference_device"])
                opt_energy_j = q_j
                variant_train_stats = {"epochs_completed": 0, "total_time_s": 0.0, "total_energy_j": 0.0, "total_energy_wh": 0.0, "total_co2e_g": 0.0}

            elif t_type == "quantization_int8_static":
                max_cal = treatment.get("max_calibration_batches")
                variant_model, q_meta, q_j = _apply_quantization_variant(
                    baseline_model,
                    quant_kind="int8_static",
                    target_device=device,
                    data_bundle=data_bundle,
                    telemetry_cfg=tel_cfg,
                    max_cal_batches=int(max_cal) if max_cal is not None else None,
                )
                extra_meta.update(q_meta)
                eval_device = torch.device(q_meta["inference_device"])
                opt_energy_j = q_j
                variant_train_stats = {"epochs_completed": 0, "total_time_s": 0.0, "total_energy_j": 0.0, "total_energy_wh": 0.0, "total_co2e_g": 0.0}

            elif t_type == "hybrid_pruning_quantization":
                amount = float(treatment.get("amount", 0.3))
                min_channels = int(treatment.get("min_channels", 8))
                finetune_epochs = int(
                    treatment.get("finetune_epochs", train_cfg.get("finetune_epochs", 1))
                )
                quant_kind = str(treatment.get("quantization", "int8_static"))
                max_cal = treatment.get("max_calibration_batches")

                with _build_monitor_for_transform("hybrid_prune", tel_cfg, sync_cuda) as mon:
                    pruned_model, p_meta = apply_structured_filter_pruning(
                        baseline_model,
                        amount=amount,
                        min_channels=min_channels,
                        physical_compaction=True,
                    )
                extra_meta.update(p_meta)
                opt_energy_j += mon.measurement.energy_j if mon.measurement else 0.0

                if finetune_epochs > 0:
                    ft_stats = train_epochs(
                        model=pruned_model,
                        train_loader=data_bundle.train_loader,
                        val_loader=data_bundle.val_loader,
                        device=device,
                        epochs=finetune_epochs,
                        lr=float(treatment.get("finetune_lr", train_cfg.get("finetune_lr", 0.01))),
                        momentum=float(train_cfg.get("momentum", 0.9)),
                        weight_decay=float(train_cfg.get("weight_decay", 5e-4)),
                        telemetry_cfg=tel_cfg,
                        stage_prefix="hybrid_finetune",
                    )
                    variant_train_stats = ft_stats
                    opt_energy_j += float(ft_stats["total_energy_j"])
                else:
                    variant_train_stats = {"epochs_completed": 0, "total_time_s": 0.0, "total_energy_j": 0.0, "total_energy_wh": 0.0, "total_co2e_g": 0.0}

                variant_model, q_meta, q_j = _apply_quantization_variant(
                    pruned_model,
                    quant_kind=quant_kind,
                    target_device=device,
                    data_bundle=data_bundle,
                    telemetry_cfg=tel_cfg,
                    max_cal_batches=int(max_cal) if max_cal is not None else None,
                )
                extra_meta.update(q_meta)
                eval_device = torch.device(q_meta["inference_device"])
                opt_energy_j += q_j

            else:
                raise ValueError(f"Unknown treatment type: '{t_type}'")

            opt_co2e_g = (opt_energy_j / 3_600_000.0) * carbon_intensity
            record = _evaluate_and_record(
                model=variant_model,
                treatment_cfg=treatment,
                seed=seed,
                eval_device=eval_device,
                data_bundle=data_bundle,
                config=config,
                train_stats=variant_train_stats,
                optimization_energy_j=opt_energy_j,
                optimization_co2e_g=opt_co2e_g,
                extra_meta=extra_meta,
                tracker=tracker,
                config_path=config_path,
            )
            records.append(record)
            completed_keys.add((seed, t_name))
            ran_any_this_seed = True
            _persist_summary(records, output_dir)
            print(
                f"--- [seed={seed}] Completed {t_name}: "
                f"acc={record['top1_accuracy']:.2f}% | "
                f"{record['disk_size_mb']:.2f} MB | "
                f"{record['energy_per_1000_inferences_j']:.2f} J/1000 inf ---",
                flush=True,
            )

    return _persist_summary(records, output_dir)
