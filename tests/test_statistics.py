"""Tests for Phase 4 formal statistics, hypothesis tests, and report generation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from generate_phase4_report import generate_phase4_report
from src.analysis.statistics import (
    aggregate_phase3_statistics,
    paired_comparison,
    summarize_series,
)


def test_summarize_series_and_constant_edge_case() -> None:
    s = summarize_series([10.0, 12.0, 14.0, 16.0, 18.0])
    assert s["n"] == 5
    assert math.isclose(s["mean"], 14.0)
    assert math.isclose(s["median"], 14.0)
    assert math.isclose(s["iqr"], 4.0)
    assert s["ci95_low"] < s["mean"] < s["ci95_high"]
    assert 0.0 <= s["shapiro_p"] <= 1.0

    # Constant values must not crash Shapiro-Wilk
    c = summarize_series([42.7, 42.7, 42.7, 42.7, 42.7])
    assert c["std"] == 0.0
    assert math.isnan(c["shapiro_p"])


def test_paired_comparison_significant_and_nonsignificant() -> None:
    base = np.array([100.0, 102.0, 98.0, 101.0, 99.0])
    much_lower = np.array([50.0, 51.0, 49.0, 50.5, 49.5])
    sig = paired_comparison(much_lower, base)
    assert sig["significant_p05"] is True
    assert sig["recommended_p"] < 0.001
    assert sig["stars"] == "***"

    no_diff = np.array([100.2, 101.8, 98.5, 100.7, 99.1])
    ns = paired_comparison(no_diff, base)
    assert ns["significant_p05"] is False
    assert ns["stars"] == "n.s."

    zero_diff = paired_comparison(base, base)
    assert zero_diff["significant_p05"] is False
    assert zero_diff["recommended_p"] == 1.0


def test_aggregate_phase3_real_dataset_and_report_outputs(tmp_path: Path) -> None:
    csv_path = Path("results/phase3_gtx1650/summary.csv")
    assert csv_path.is_file()
    df = pd.read_csv(csv_path)

    master_df, hyp_df = aggregate_phase3_statistics(df)
    assert len(master_df) == 12
    assert len(master_df[master_df["eval_device"] == "cuda"]) == 7
    assert len(master_df[master_df["eval_device"] == "cpu"]) == 5
    assert not hyp_df.empty

    cuda_idx = master_df[master_df["eval_device"] == "cuda"].set_index("treatment_name")
    cpu_idx = master_df[master_df["eval_device"] == "cpu"].set_index("treatment_name")

    # Strictly dominated treatments across N=5
    assert bool(cuda_idx.loc["prune_unstructured_l1_50", "is_pareto_2d"]) is False
    assert bool(cuda_idx.loc["hybrid_prune50_fp16", "is_pareto_2d"]) is False
    assert bool(cpu_idx.loc["quant_int8_dynamic", "is_pareto_2d"]) is False
    assert float(cuda_idx.loc["quant_fp16", "delta_energy_per_1000_pct_mean"]) > 150.0

    # Structured L2 50% and static/hybrid INT8 are Pareto-optimal & statistically significant
    assert bool(cuda_idx.loc["prune_structured_l2_50", "is_pareto_3d"]) is True
    assert float(cuda_idx.loc["prune_structured_l2_50", "p_energy_rec"]) < 0.001
    assert bool(cpu_idx.loc["quant_int8_static", "is_pareto_3d"]) is True
    assert float(cpu_idx.loc["quant_int8_static", "p_energy_rec"]) < 0.001
    assert bool(cpu_idx.loc["hybrid_prune50_int8_static", "is_pareto_3d"]) is True
    assert float(cpu_idx.loc["hybrid_prune50_int8_static", "p_energy_rec"]) < 0.001

    # Unstructured pruning and dynamic INT8 show no significant energy reduction
    assert float(cuda_idx.loc["prune_unstructured_l1_50", "p_energy_rec"]) > 0.05
    assert float(cpu_idx.loc["quant_int8_dynamic", "p_energy_rec"]) > 0.05

    outputs = generate_phase4_report(csv_path, tmp_path / "phase4")
    for path in outputs.values():
        assert path.is_file() and path.stat().st_size > 0
