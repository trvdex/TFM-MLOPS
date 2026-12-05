"""Multicriteria evaluation: relative deltas, Pareto optimality, and break-even N*."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def relative_change_pct(compressed_value: float | None, baseline_value: float | None) -> float | None:
    """Compute relative percentage change: ((compressed - baseline) / baseline) * 100."""
    if compressed_value is None or baseline_value is None:
        return None
    if baseline_value == 0.0 or np.isnan(baseline_value) or np.isnan(compressed_value):
        return None
    return ((float(compressed_value) - float(baseline_value)) / float(baseline_value)) * 100.0


def compute_break_even_inferences(
    optimization_energy_j: float,
    baseline_energy_per_inf_j: float,
    compressed_energy_per_inf_j: float,
) -> float | None:
    """Compute break-even inference volume N* = Delta_E_opt / (e_base - e_comp).

    Returns:
      - 0.0 if optimization_energy_j <= 0 and compressed saves energy per inference
      - None if e_base <= e_comp (no positive energy saving per inference)
      - N* > 0 otherwise
    """
    delta_per_inf = float(baseline_energy_per_inf_j) - float(compressed_energy_per_inf_j)
    if delta_per_inf <= 0.0:
        return None
    if optimization_energy_j <= 0.0:
        return 0.0
    return float(optimization_energy_j) / delta_per_inf


def compute_pareto_front(
    df: pd.DataFrame,
    objectives: list[str] | None = None,
) -> pd.DataFrame:
    """Identify non-dominated Pareto-optimal configurations (minimizing all objectives)."""
    result = df.copy()
    if result.empty:
        result["is_pareto_optimal"] = pd.Series(dtype=bool)
        return result

    if "error_rate" not in result.columns and "top1_accuracy" in result.columns:
        result["error_rate"] = 100.0 - result["top1_accuracy"].astype(float)

    obj_cols = objectives or [
        "error_rate",
        "energy_per_1000_inferences_j",
        "latency_ms_per_sample",
    ]
    matrix = result[obj_cols].astype(float).to_numpy()
    n = matrix.shape[0]
    is_optimal = np.ones(n, dtype=bool)

    for i in range(n):
        if not is_optimal[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            # Row j dominates row i if j <= i in all objectives and j < i in at least one
            if np.all(matrix[j] <= matrix[i]) and np.any(matrix[j] < matrix[i]):
                is_optimal[i] = False
                break

    result["is_pareto_optimal"] = is_optimal
    return result


def _pick_group_baseline_name(
    group: pd.DataFrame,
    default_baseline_name: str,
    eval_device: str | None = None,
) -> str | None:
    """Select the reference baseline treatment name for a (seed[, eval_device]) group."""
    names = set(group["treatment_name"].astype(str))
    if eval_device == "cpu" and "baseline_fp32_cpu" in names:
        return "baseline_fp32_cpu"
    if default_baseline_name in names:
        return default_baseline_name
    return None


def build_comparison_table(
    records: list[dict[str, Any]],
    baseline_name: str = "baseline_fp32",
    group_by_device: bool = True,
) -> pd.DataFrame:
    """Build enriched comparison table with per-seed[/device] deltas, N*, and Pareto flag."""
    df = pd.DataFrame(records)
    if df.empty:
        return df

    df["error_rate"] = 100.0 - df["top1_accuracy"].astype(float)

    delta_targets = [
        ("top1_accuracy", "delta_accuracy_pct"),
        ("disk_size_mb", "delta_disk_size_pct"),
        ("nonzero_params", "delta_nonzero_params_pct"),
        ("gflops", "delta_gflops_pct"),
        ("latency_ms_per_sample", "delta_latency_pct"),
        ("energy_per_1000_inferences_j", "delta_energy_per_1000_pct"),
        ("inference_co2e_g", "delta_inference_co2e_pct"),
    ]
    for _, col_out in delta_targets:
        df[col_out] = np.nan
    df["break_even_inferences"] = np.nan

    use_device_groups = group_by_device and "eval_device" in df.columns
    group_cols = ["seed", "eval_device"] if use_device_groups else ["seed"]

    for keys, group in df.groupby(group_cols, dropna=False):
        if use_device_groups:
            seed_val, dev_val = keys
            mask = (df["seed"] == seed_val) & (df["eval_device"] == dev_val)
            ref_name = _pick_group_baseline_name(group, baseline_name, eval_device=str(dev_val))
        else:
            seed_val = keys[0] if isinstance(keys, tuple) else keys
            mask = df["seed"] == seed_val
            ref_name = _pick_group_baseline_name(group, baseline_name)

        if ref_name is None:
            continue

        base = group[group["treatment_name"] == ref_name].iloc[0]

        for src_col, out_col in delta_targets:
            base_val = base.get(src_col)
            df.loc[mask, out_col] = df.loc[mask, src_col].apply(
                lambda v, bv=base_val: relative_change_pct(v, bv)
            )

        e_base_inf = float(base.get("energy_per_inference_j", 0.0))
        for idx in df[mask].index:
            t_name = df.at[idx, "treatment_name"]
            if t_name == ref_name:
                df.at[idx, "break_even_inferences"] = 0.0
            else:
                opt_j = float(df.at[idx, "optimization_energy_j"] or 0.0)
                e_comp_inf = float(df.at[idx, "energy_per_inference_j"] or 0.0)
                n_star = compute_break_even_inferences(opt_j, e_base_inf, e_comp_inf)
                df.at[idx, "break_even_inferences"] = np.nan if n_star is None else n_star

    if use_device_groups:
        df["is_pareto_optimal"] = False
        for dev_val, dev_group in df.groupby("eval_device", dropna=False):
            pareto_sub = compute_pareto_front(dev_group)
            df.loc[pareto_sub.index, "is_pareto_optimal"] = pareto_sub["is_pareto_optimal"]
    else:
        df = compute_pareto_front(df)

    return df
