"""Dual energy telemetry monitor (CodeCarbon + PyJoules + NVML) and thermal cool-down."""

from __future__ import annotations

import threading
import time
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any

import torch


@dataclass
class EnergyMeasurement:
    """Unified physical energy, power, duration, and carbon emissions measurement."""

    stage: str
    duration_s: float
    energy_kwh: float
    energy_wh: float
    energy_j: float
    cpu_energy_j: float
    gpu_energy_j: float
    ram_energy_j: float
    avg_power_w: float
    co2e_g: float
    carbon_intensity_g_per_kwh: float
    codecarbon_energy_j: float | None = None
    codecarbon_co2e_g: float | None = None
    pyjoules_energy_j: float | None = None
    nvml_gpu_energy_j: float | None = None
    nvml_gpu_avg_power_w: float | None = None
    nvml_gpu_max_temp_c: float | None = None
    nvml_samples: int = 0
    backends_used: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert measurement to plain serializable dictionary."""
        return asdict(self)


class _NVMLSampler:
    """High-frequency NVIDIA GPU power and temperature sampler via pynvml."""

    def __init__(self, gpu_index: int = 0, poll_interval_s: float = 0.05) -> None:
        self.gpu_index = gpu_index
        self.poll_interval_s = max(0.01, float(poll_interval_s))
        self.available = False
        self._pynvml: Any = None
        self._handle: Any = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[tuple[float, float, float]] = []

    def start(self) -> bool:
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            # Probe power reading once to verify sensor support
            _ = pynvml.nvmlDeviceGetPowerUsage(handle)
            self._pynvml = pynvml
            self._handle = handle
            self.available = True
        except Exception:
            self.available = False
            return False

        self._samples = []
        self._stop_event.clear()
        self._record_sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def _record_sample(self) -> None:
        if not self.available or self._pynvml is None or self._handle is None:
            return
        try:
            t = time.perf_counter()
            power_w = float(self._pynvml.nvmlDeviceGetPowerUsage(self._handle)) / 1000.0
            try:
                temp_c = float(
                    self._pynvml.nvmlDeviceGetTemperature(
                        self._handle, self._pynvml.NVML_TEMPERATURE_GPU
                    )
                )
            except Exception:
                temp_c = float("nan")
            self._samples.append((t, power_w, temp_c))
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop_event.wait(self.poll_interval_s):
            self._record_sample()

    def stop(self) -> dict[str, Any]:
        if not self.available:
            return {
                "gpu_energy_j": None,
                "gpu_avg_power_w": None,
                "gpu_max_temp_c": None,
                "samples": 0,
            }

        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._record_sample()

        try:
            if self._pynvml is not None:
                self._pynvml.nvmlShutdown()
        except Exception:
            pass

        if len(self._samples) < 2:
            return {
                "gpu_energy_j": None,
                "gpu_avg_power_w": None,
                "gpu_max_temp_c": None,
                "samples": len(self._samples),
            }

        energy_j = 0.0
        for (t0, p0, _), (t1, p1, _) in zip(self._samples[:-1], self._samples[1:]):
            dt = max(0.0, t1 - t0)
            energy_j += 0.5 * (p0 + p1) * dt

        total_dt = max(1e-9, self._samples[-1][0] - self._samples[0][0])
        avg_power_w = energy_j / total_dt
        temps = [s[2] for s in self._samples if s[2] == s[2]]  # filter NaN
        max_temp = max(temps) if temps else None

        return {
            "gpu_energy_j": energy_j,
            "gpu_avg_power_w": avg_power_w,
            "gpu_max_temp_c": max_temp,
            "samples": len(self._samples),
        }


class _PyJoulesWrapper:
    """Defensive wrapper around PyJoules for Linux RAPL/NVML microjoule counters."""

    def __init__(self) -> None:
        self.available = False
        self._meter: Any = None

    def start(self) -> bool:
        try:
            from pyJoules.device import DeviceFactory
            from pyJoules.energy_meter import EnergyMeter

            devices = DeviceFactory.create_devices()
            if not devices:
                return False
            self._meter = EnergyMeter(devices)
            self._meter.start()
            self.available = True
            return True
        except Exception:
            self.available = False
            self._meter = None
            return False

    def stop(self) -> float | None:
        if not self.available or self._meter is None:
            return None
        try:
            self._meter.stop()
            trace = self._meter.get_trace()
            total_uj = 0.0
            for sample in trace:
                for val in sample.energy.values():
                    if val is not None:
                        total_uj += float(val)
            return total_uj / 1_000_000.0
        except Exception:
            return None


class EnergyMonitor:
    """Context manager combining CodeCarbon, PyJoules, and NVML with fixed I_red CO2e."""

    def __init__(
        self,
        stage: str,
        carbon_intensity_g_per_kwh: float = 150.0,
        country_iso_code: str = "ESP",
        enable_codecarbon: bool = True,
        enable_pyjoules: bool = True,
        enable_nvml: bool = True,
        nvml_poll_interval_s: float = 0.05,
        sync_cuda: bool = True,
        gpu_index: int = 0,
    ) -> None:
        self.stage = stage
        self.carbon_intensity_g_per_kwh = float(carbon_intensity_g_per_kwh)
        self.country_iso_code = country_iso_code
        self.enable_codecarbon = enable_codecarbon
        self.enable_pyjoules = enable_pyjoules
        self.enable_nvml = enable_nvml
        self.nvml_poll_interval_s = nvml_poll_interval_s
        self.sync_cuda = sync_cuda
        self.gpu_index = gpu_index

        self._t0: float = 0.0
        self._cc_tracker: Any = None
        self._nvml = _NVMLSampler(gpu_index=gpu_index, poll_interval_s=nvml_poll_interval_s)
        self._pyjoules = _PyJoulesWrapper()
        self._backends: list[str] = []
        self.measurement: EnergyMeasurement | None = None

    def __enter__(self) -> EnergyMonitor:
        if self.sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()

        self._backends = ["wall_clock"]

        if self.enable_nvml and self._nvml.start():
            self._backends.append("nvml")

        if self.enable_pyjoules and self._pyjoules.start():
            self._backends.append("pyjoules")

        if self.enable_codecarbon:
            try:
                from codecarbon import OfflineEmissionsTracker

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    self._cc_tracker = OfflineEmissionsTracker(
                        project_name=f"tfm_{self.stage}",
                        country_iso_code=self.country_iso_code,
                        save_to_file=False,
                        log_level="error",
                        measure_power_secs=1,
                        allow_multiple_runs=True,
                    )
                self._cc_tracker.start()
                self._backends.append("codecarbon")
            except Exception:
                self._cc_tracker = None

        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.sync_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()

        duration_s = max(1e-9, time.perf_counter() - self._t0)

        cc_energy_j: float | None = None
        cc_cpu_j = 0.0
        cc_gpu_j = 0.0
        cc_ram_j = 0.0
        cc_co2e_g: float | None = None

        if self._cc_tracker is not None:
            try:
                emissions_kg = self._cc_tracker.stop()
                data = getattr(self._cc_tracker, "final_emissions_data", None)
                if data is not None:
                    cc_energy_j = float(getattr(data, "energy_consumed", 0.0) or 0.0) * 3_600_000.0
                    cc_cpu_j = float(getattr(data, "cpu_energy", 0.0) or 0.0) * 3_600_000.0
                    cc_gpu_j = float(getattr(data, "gpu_energy", 0.0) or 0.0) * 3_600_000.0
                    cc_ram_j = float(getattr(data, "ram_energy", 0.0) or 0.0) * 3_600_000.0
                    cc_em = getattr(data, "emissions", emissions_kg)
                    if cc_em is not None:
                        cc_co2e_g = float(cc_em) * 1000.0
            except Exception:
                pass

        pj_energy_j = self._pyjoules.stop()
        nvml_stats = self._nvml.stop()
        nvml_gpu_j = nvml_stats["gpu_energy_j"]

        # Reconcile component and total energy deterministically
        cpu_energy_j = cc_cpu_j
        ram_energy_j = cc_ram_j
        gpu_energy_j = (
            nvml_gpu_j
            if (nvml_gpu_j is not None and nvml_gpu_j > 0.0 and cc_gpu_j <= 0.0)
            else cc_gpu_j
        )

        if cc_energy_j is not None and cc_energy_j > 0.0:
            if nvml_gpu_j is not None and nvml_gpu_j > 0.0 and cc_gpu_j <= 0.0:
                total_energy_j = max(cc_energy_j, cpu_energy_j + gpu_energy_j + ram_energy_j)
            else:
                total_energy_j = cc_energy_j
        elif pj_energy_j is not None and pj_energy_j > 0.0:
            total_energy_j = pj_energy_j + (nvml_gpu_j or 0.0)
        elif nvml_gpu_j is not None and nvml_gpu_j > 0.0:
            total_energy_j = nvml_gpu_j
        else:
            total_energy_j = 0.0

        energy_wh = total_energy_j / 3600.0
        energy_kwh = total_energy_j / 3_600_000.0
        avg_power_w = total_energy_j / duration_s
        co2e_g = energy_kwh * self.carbon_intensity_g_per_kwh

        self.measurement = EnergyMeasurement(
            stage=self.stage,
            duration_s=duration_s,
            energy_kwh=energy_kwh,
            energy_wh=energy_wh,
            energy_j=total_energy_j,
            cpu_energy_j=cpu_energy_j,
            gpu_energy_j=gpu_energy_j,
            ram_energy_j=ram_energy_j,
            avg_power_w=avg_power_w,
            co2e_g=co2e_g,
            carbon_intensity_g_per_kwh=self.carbon_intensity_g_per_kwh,
            codecarbon_energy_j=cc_energy_j,
            codecarbon_co2e_g=cc_co2e_g,
            pyjoules_energy_j=pj_energy_j,
            nvml_gpu_energy_j=nvml_gpu_j,
            nvml_gpu_avg_power_w=nvml_stats["gpu_avg_power_w"],
            nvml_gpu_max_temp_c=nvml_stats["gpu_max_temp_c"],
            nvml_samples=nvml_stats["samples"],
            backends_used=list(self._backends),
        )


def wait_for_thermal_cooldown(
    cooldown_seconds: float,
    target_gpu_temp_c: float | None = None,
    max_wait_seconds: float = 180.0,
    gpu_index: int = 0,
) -> dict[str, Any]:
    """Pause between controlled local runs and optionally wait for GPU cool-down."""
    start = time.perf_counter()
    if cooldown_seconds > 0:
        time.sleep(float(cooldown_seconds))

    final_temp: float | None = None
    if target_gpu_temp_c is not None:
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
            while True:
                temp = float(
                    pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                )
                final_temp = temp
                elapsed = time.perf_counter() - start
                if temp <= float(target_gpu_temp_c) or elapsed >= float(max_wait_seconds):
                    break
                time.sleep(2.0)
            pynvml.nvmlShutdown()
        except Exception:
            final_temp = None

    return {
        "waited_s": time.perf_counter() - start,
        "final_gpu_temp_c": final_temp,
    }
