"""Tests for relative deltas, break-even N*, and Pareto optimality."""

from __future__ import annotations

import math

from src.analysis.multicriteria import (
    build_comparison_table,
    compute_break_even_inferences,
    relative_change_pct,
)


def test_relative_change_and_break_even() -> None:
    assert math.isclose(relative_change_pct(30.0, 40.0) or 0.0, -25.0)
    # Optimization spent 1000 J, saves 0.05 J/inf -> break-even at 20,000 inferences
    n_star = compute_break_even_inferences(
        optimization_energy_j=1000.0,
        baseline_energy_per_inf_j=0.10,
        compressed_energy_per_inf_j=0.05,
    )
    assert n_star is not None and math.isclose(n_star, 20_000.0)

    # No energy saving per inference -> cannot amortize
    assert (
        compute_break_even_inferences(
            optimization_energy_j=500.0,
            baseline_energy_per_inf_j=0.05,
            compressed_energy_per_inf_j=0.06,
        )
        is None
    )


def test_pareto_front_and_comparison_table() -> None:
    records = [
        {
            "seed": 42,
            "treatment_name": "baseline_fp32",
            "top1_accuracy": 90.0,
            "disk_size_mb": 42.0,
            "nonzero_params": 11_000_000,
            "gflops": 1.1,
            "latency_ms_per_sample": 5.0,
            "energy_per_inference_j": 0.10,
            "energy_per_1000_inferences_j": 100.0,
            "inference_co2e_g": 0.004,
            "optimization_energy_j": 0.0,
        },
        {
            "seed": 42,
            "treatment_name": "quant_int8_static",
            "top1_accuracy": 89.5,
            "disk_size_mb": 11.0,
            "nonzero_params": 11_000_000,
            "gflops": 1.1,
            "latency_ms_per_sample": 2.0,
            "energy_per_inference_j": 0.04,
            "energy_per_1000_inferences_j": 40.0,
            "inference_co2e_g": 0.0016,
            "optimization_energy_j": 6.0,
        },
        {
            "seed": 42,
            "treatment_name": "dominated_variant",
            "top1_accuracy": 80.0,
            "disk_size_mb": 30.0,
            "nonzero_params": 8_000_000,
            "gflops": 0.9,
            "latency_ms_per_sample": 6.0,
            "energy_per_inference_j": 0.12,
            "energy_per_1000_inferences_j": 120.0,
            "inference_co2e_g": 0.0048,
            "optimization_energy_j": 200.0,
        },
    ]

    df = build_comparison_table(records)
    by_name = df.set_index("treatment_name")
    assert bool(by_name.loc["baseline_fp32", "is_pareto_optimal"]) is True
    assert bool(by_name.loc["quant_int8_static", "is_pareto_optimal"]) is True
    assert bool(by_name.loc["dominated_variant", "is_pareto_optimal"]) is False
    assert math.isclose(float(by_name.loc["quant_int8_static", "delta_energy_per_1000_pct"]), -60.0)
    assert math.isclose(float(by_name.loc["quant_int8_static", "break_even_inferences"]), 100.0)


def test_per_device_pareto_and_baseline_grouping() -> None:
    records = [
        {
            "seed": 42,
            "eval_device": "cuda",
            "treatment_name": "baseline_fp32",
            "top1_accuracy": 93.0,
            "disk_size_mb": 42.7,
            "nonzero_params": 11_000_000,
            "gflops": 1.11,
            "latency_ms_per_sample": 0.35,
            "energy_per_inference_j": 0.028,
            "energy_per_1000_inferences_j": 28.0,
            "inference_co2e_g": 0.01,
            "optimization_energy_j": 0.0,
        },
        {
            "seed": 42,
            "eval_device": "cuda",
            "treatment_name": "quant_fp16",
            "top1_accuracy": 93.0,
            "disk_size_mb": 21.3,
            "nonzero_params": 11_000_000,
            "gflops": 1.11,
            "latency_ms_per_sample": 0.25,
            "energy_per_inference_j": 0.019,
            "energy_per_1000_inferences_j": 19.0,
            "inference_co2e_g": 0.007,
            "optimization_energy_j": 0.0,
        },
        {
            "seed": 42,
            "eval_device": "cpu",
            "treatment_name": "baseline_fp32_cpu",
            "top1_accuracy": 93.0,
            "disk_size_mb": 42.7,
            "nonzero_params": 11_000_000,
            "gflops": 1.11,
            "latency_ms_per_sample": 20.0,
            "energy_per_inference_j": 0.90,
            "energy_per_1000_inferences_j": 900.0,
            "inference_co2e_g": 0.37,
            "optimization_energy_j": 0.0,
        },
        {
            "seed": 42,
            "eval_device": "cpu",
            "treatment_name": "quant_int8_static",
            "top1_accuracy": 93.0,
            "disk_size_mb": 10.7,
            "nonzero_params": 11_000_000,
            "gflops": 1.11,
            "latency_ms_per_sample": 10.0,
            "energy_per_inference_j": 0.45,
            "energy_per_1000_inferences_j": 450.0,
            "inference_co2e_g": 0.185,
            "optimization_energy_j": 9.0,
        },
    ]

    df = build_comparison_table(records, group_by_device=True)
    by_name = df.set_index("treatment_name")
    assert bool(by_name.loc["quant_fp16", "is_pareto_optimal"]) is True
    assert bool(by_name.loc["quant_int8_static", "is_pareto_optimal"]) is True
    assert math.isclose(float(by_name.loc["quant_int8_static", "delta_energy_per_1000_pct"]), -50.0)
    assert math.isclose(float(by_name.loc["quant_int8_static", "break_even_inferences"]), 20.0)
