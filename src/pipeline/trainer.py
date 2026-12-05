"""Energy-instrumented PyTorch training and post-pruning fine-tuning loop."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.telemetry.energy_monitor import EnergyMonitor
from src.tracking.mlflow_logger import MLflowTracker


def _evaluate_quick_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    """Compute validation loss and accuracy (%) without altering training state permanently."""
    was_training = model.training
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            total_loss += float(loss.item()) * int(targets.size(0))
            preds = outputs.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += int(targets.size(0))

    model.train(was_training)
    avg_loss = total_loss / max(1, total)
    acc = (100.0 * correct / max(1, total))
    return avg_loss, acc


def train_epochs(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    telemetry_cfg: dict[str, Any],
    tracker: MLflowTracker | None = None,
    stage_prefix: str = "train",
) -> dict[str, Any]:
    """Train or fine-tune a model with per-epoch energy telemetry and MLflow logging."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(lr),
        momentum=float(momentum),
        weight_decay=float(weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(epochs))
    )
    sync_cuda = device.type == "cuda" and torch.cuda.is_available()

    history: list[dict[str, Any]] = []
    total_time_s = 0.0
    total_energy_j = 0.0
    total_energy_wh = 0.0
    total_co2e_g = 0.0

    for epoch in range(1, int(epochs) + 1):
        monitor = EnergyMonitor(
            stage=f"{stage_prefix}_epoch_{epoch}",
            carbon_intensity_g_per_kwh=float(
                telemetry_cfg.get("carbon_intensity_g_per_kwh", 150.0)
            ),
            country_iso_code=str(telemetry_cfg.get("country_iso_code", "ESP")),
            enable_codecarbon=bool(telemetry_cfg.get("enable_codecarbon", True)),
            enable_pyjoules=bool(telemetry_cfg.get("enable_pyjoules", True)),
            enable_nvml=bool(telemetry_cfg.get("enable_nvml", True)),
            nvml_poll_interval_s=float(telemetry_cfg.get("nvml_poll_interval_s", 0.05)),
            sync_cuda=sync_cuda,
        )

        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        with monitor:
            for images, targets in train_loader:
                images = images.to(device)
                targets = targets.to(device)

                optimizer.zero_grad(set_to_none=True)
                outputs = model(images)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                batch_size = int(targets.size(0))
                running_loss += float(loss.item()) * batch_size
                correct += int((outputs.argmax(dim=1) == targets).sum().item())
                total += batch_size

            scheduler.step()

        meas = monitor.measurement
        assert meas is not None

        train_loss = running_loss / max(1, total)
        train_acc = 100.0 * correct / max(1, total)
        val_loss, val_acc = _evaluate_quick_accuracy(model, val_loader, device)

        total_time_s += meas.duration_s
        total_energy_j += meas.energy_j
        total_energy_wh += meas.energy_wh
        total_co2e_g += meas.co2e_g

        epoch_stats = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "epoch_duration_s": meas.duration_s,
            "epoch_energy_j": meas.energy_j,
            "epoch_energy_wh": meas.energy_wh,
            "epoch_co2e_g": meas.co2e_g,
            "epoch_avg_power_w": meas.avg_power_w,
        }
        history.append(epoch_stats)
        print(
            f"[{stage_prefix}] Epoch {epoch:02d}/{int(epochs):02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2f}% | "
            f"val_acc={val_acc:.2f}% | {meas.duration_s:.1f}s | {meas.energy_wh:.4f} Wh",
            flush=True,
        )

        if tracker is not None:
            tracker.log_metrics(
                {
                    f"{stage_prefix}_train_loss": train_loss,
                    f"{stage_prefix}_train_accuracy": train_acc,
                    f"{stage_prefix}_val_loss": val_loss,
                    f"{stage_prefix}_val_accuracy": val_acc,
                    f"{stage_prefix}_epoch_duration_s": meas.duration_s,
                    f"{stage_prefix}_epoch_energy_j": meas.energy_j,
                    f"{stage_prefix}_epoch_energy_wh": meas.energy_wh,
                    f"{stage_prefix}_epoch_co2e_g": meas.co2e_g,
                },
                step=epoch,
            )

    n_epochs = max(1, len(history))
    return {
        "epochs_completed": len(history),
        "total_time_s": total_time_s,
        "total_energy_j": total_energy_j,
        "total_energy_wh": total_energy_wh,
        "total_co2e_g": total_co2e_g,
        "mean_epoch_time_s": total_time_s / n_epochs,
        "mean_epoch_energy_wh": total_energy_wh / n_epochs,
        "final_val_accuracy": history[-1]["val_accuracy"] if history else 0.0,
        "history": history,
    }
