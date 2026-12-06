"""Formal statistical aggregation, hypothesis testing, and Phase 4 reporting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.analysis.multicriteria import compute_break_even_inferences, compute_pareto_front


def _significance_stars(p_val: float | None) -> str:
    if p_val is None or np.isnan(p_val):
        return "—"
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return "n.s."


def summarize_series(values: pd.Series | np.ndarray | list[float]) -> dict[str, Any]:
    """Compute parametric (mean, SD, 95% CI), non-parametric (median, IQR), and Shapiro-Wilk."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)

    if n == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "std": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
            "ci95_halfwidth": np.nan,
            "median": np.nan,
            "iqr": np.nan,
            "shapiro_stat": np.nan,
            "shapiro_p": np.nan,
            "is_normal_p05": False,
        }

    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    q75, q25 = np.percentile(arr, [75, 25])
    iqr_val = float(q75 - q25)

    if n >= 2:
        std_val = float(np.std(arr, ddof=1))
        sem = std_val / float(np.sqrt(n))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        halfwidth = t_crit * sem
        ci_low = mean_val - halfwidth
        ci_high = mean_val + halfwidth
    else:
        std_val = 0.0
        halfwidth = 0.0
        ci_low = mean_val
        ci_high = mean_val

    if n >= 3 and float(np.ptp(arr)) > 1e-15:
        shapiro_res = stats.shapiro(arr)
        sh_stat = float(shapiro_res.statistic)
        sh_p = float(shapiro_res.pvalue)
        is_normal = bool(sh_p >= 0.05)
    else:
        sh_stat = np.nan
        sh_p = np.nan
        is_normal = False

    return {
        "n": n,
        "mean": mean_val,
        "std": std_val,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "ci95_halfwidth": halfwidth,
        "median": median_val,
        "iqr": iqr_val,
        "shapiro_stat": sh_stat,
        "shapiro_p": sh_p,
        "is_normal_p05": is_normal,
    }


def paired_comparison(
    comp_values: pd.Series | np.ndarray | list[float],
    base_values: pd.Series | np.ndarray | list[float],
) -> dict[str, Any]:
    """Compare paired replicates using Shapiro-Wilk on diffs, paired t-test, and Wilcoxon."""
    comp = np.asarray(comp_values, dtype=float)
    base = np.asarray(base_values, dtype=float)
    if comp.shape != base.shape:
        raise ValueError(f"Paired arrays must match shape: {comp.shape} vs {base.shape}")

    valid = np.isfinite(comp) & np.isfinite(base)
    comp = comp[valid]
    base = base[valid]
    diff = comp - base
    n = int(diff.size)

    if n < 2 or np.allclose(diff, 0.0, atol=1e-15):
        return {
            "n_pairs": n,
            "diff_mean": float(np.mean(diff)) if n > 0 else np.nan,
            "diff_std": 0.0 if n > 0 else np.nan,
            "diff_shapiro_p": np.nan,
            "t_stat": 0.0 if n > 0 else np.nan,
            "t_p": 1.0 if n > 0 else np.nan,
            "wilcoxon_stat": 0.0 if n > 0 else np.nan,
            "wilcoxon_p": 1.0 if n > 0 else np.nan,
            "recommended_test": "wilcoxon",
            "recommended_p": 1.0 if n > 0 else np.nan,
            "significant_p05": False,
            "stars": "n.s." if n > 0 else "—",
        }

    diff_mean = float(np.mean(diff))
    diff_std = float(np.std(diff, ddof=1))

    if n >= 3 and float(np.ptp(diff)) > 1e-15:
        sh_p = float(stats.shapiro(diff).pvalue)
        is_normal_diff = sh_p >= 0.05
    else:
        sh_p = np.nan
        is_normal_diff = True

    if float(np.ptp(diff)) <= 1e-15:
        t_stat, t_p = np.nan, np.nan
    else:
        t_res = stats.ttest_rel(comp, base)
        t_stat = float(t_res.statistic)
        t_p = float(t_res.pvalue)

    try:
        w_res = stats.wilcoxon(diff, zero_method="wilcox")
        w_stat = float(w_res.statistic)
        w_p = float(w_res.pvalue)
    except Exception:
        w_stat = 0.0
        w_p = 1.0

    if is_normal_diff and np.isfinite(t_p):
        rec_test = "paired_t"
        rec_p = t_p
    else:
        rec_test = "wilcoxon"
        rec_p = w_p

    return {
        "n_pairs": n,
        "diff_mean": diff_mean,
        "diff_std": diff_std,
        "diff_shapiro_p": sh_p,
        "t_stat": t_stat,
        "t_p": t_p,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
        "recommended_test": rec_test,
        "recommended_p": rec_p,
        "significant_p05": bool(rec_p < 0.05),
        "stars": _significance_stars(rec_p),
    }


def aggregate_phase3_statistics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate N-seed Phase 3 runs per device into master and hypothesis test tables."""
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    summary_metrics = [
        "top1_accuracy",
        "macro_f1",
        "latency_ms_per_sample",
        "energy_per_1000_inferences_j",
        "inference_co2e_g",
        "optimization_energy_j",
        "train_energy_wh",
    ]
    delta_metrics = [
        "delta_accuracy_pct",
        "delta_disk_size_pct",
        "delta_latency_pct",
        "delta_energy_per_1000_pct",
        "delta_inference_co2e_pct",
    ]
    hypothesis_metrics = [
        "top1_accuracy",
        "latency_ms_per_sample",
        "energy_per_1000_inferences_j",
        "inference_co2e_g",
    ]

    master_rows: list[dict[str, Any]] = []
    hypothesis_rows: list[dict[str, Any]] = []

    devices = list(df["eval_device"].dropna().unique()) if "eval_device" in df.columns else ["all"]

    for dev in devices:
        sub = df[df["eval_device"] == dev].copy() if dev != "all" else df.copy()
        base_name = "baseline_fp32_cpu" if dev == "cpu" else "baseline_fp32"
        if base_name not in set(sub["treatment_name"].astype(str)):
            base_name = "baseline_fp32"
        base_df = sub[sub["treatment_name"] == base_name].sort_values("seed")

        for t_name, grp in sub.groupby("treatment_name", sort=False):
            grp = grp.sort_values("seed")
            row: dict[str, Any] = {
                "eval_device": dev,
                "treatment_name": t_name,
                "treatment_type": str(grp["treatment_type"].iloc[0])
                if "treatment_type" in grp.columns
                else str(t_name),
                "n_seeds": int(len(grp)),
                "disk_size_mb": float(grp["disk_size_mb"].mean()),
                "nonzero_params": float(grp["nonzero_params"].mean()),
                "gflops": float(grp["gflops"].mean()),
            }

            for m in summary_metrics:
                if m in grp.columns:
                    s = summarize_series(grp[m])
                    row[f"{m}_mean"] = s["mean"]
                    row[f"{m}_std"] = s["std"]
                    row[f"{m}_ci95"] = s["ci95_halfwidth"]
                    row[f"{m}_median"] = s["median"]
                    row[f"{m}_iqr"] = s["iqr"]
                    row[f"{m}_shapiro_p"] = s["shapiro_p"]

            for dm in delta_metrics:
                if dm in grp.columns:
                    s = summarize_series(grp[dm])
                    row[f"{dm}_mean"] = s["mean"]
                    row[f"{dm}_std"] = s["std"]

            row["error_rate_mean"] = 100.0 - float(row["top1_accuracy_mean"])

            # Break-even N* aggregated from means and median across seeds
            if "break_even_inferences" in grp.columns and grp["break_even_inferences"].notna().any():
                b_stats = summarize_series(grp["break_even_inferences"].dropna())
                row["break_even_median"] = b_stats["median"]
                row["break_even_iqr"] = b_stats["iqr"]
            else:
                row["break_even_median"] = np.nan
                row["break_even_iqr"] = np.nan

            if t_name == base_name or base_df.empty:
                row["break_even_from_means"] = 0.0
            else:
                e_base_inf_mean = float(base_df["energy_per_1000_inferences_j"].mean()) / 1000.0
                e_comp_inf_mean = float(row["energy_per_1000_inferences_j_mean"]) / 1000.0
                opt_mean = float(row.get("optimization_energy_j_mean", 0.0) or 0.0)
                n_star_mean = compute_break_even_inferences(
                    opt_mean, e_base_inf_mean, e_comp_inf_mean
                )
                row["break_even_from_means"] = np.nan if n_star_mean is None else n_star_mean

            # Paired hypothesis tests aligning by seed
            merged = pd.merge(
                grp[["seed", *hypothesis_metrics]],
                base_df[["seed", *hypothesis_metrics]],
                on="seed",
                suffixes=("_comp", "_base"),
            )

            for hm in hypothesis_metrics:
                if t_name == base_name or merged.empty:
                    comp_res = {
                        "n_pairs": len(grp),
                        "diff_mean": 0.0,
                        "diff_std": 0.0,
                        "diff_shapiro_p": np.nan,
                        "t_stat": np.nan,
                        "t_p": np.nan,
                        "wilcoxon_stat": np.nan,
                        "wilcoxon_p": np.nan,
                        "recommended_test": "baseline",
                        "recommended_p": np.nan,
                        "significant_p05": False,
                        "stars": "—",
                    }
                else:
                    comp_res = paired_comparison(
                        merged[f"{hm}_comp"].to_numpy(),
                        merged[f"{hm}_base"].to_numpy(),
                    )

                hypothesis_rows.append(
                    {
                        "eval_device": dev,
                        "treatment_name": t_name,
                        "baseline_name": base_name,
                        "metric": hm,
                        **comp_res,
                    }
                )

                if hm == "energy_per_1000_inferences_j":
                    row["p_energy_t"] = comp_res["t_p"]
                    row["p_energy_wilcoxon"] = comp_res["wilcoxon_p"]
                    row["p_energy_rec"] = comp_res["recommended_p"]
                    row["sig_energy"] = comp_res["stars"]
                elif hm == "latency_ms_per_sample":
                    row["p_latency_t"] = comp_res["t_p"]
                    row["p_latency_wilcoxon"] = comp_res["wilcoxon_p"]
                    row["p_latency_rec"] = comp_res["recommended_p"]
                    row["sig_latency"] = comp_res["stars"]
                elif hm == "top1_accuracy":
                    row["p_acc_rec"] = comp_res["recommended_p"]
                    row["sig_acc"] = comp_res["stars"]

            master_rows.append(row)

    master_df = pd.DataFrame(master_rows)
    hypothesis_df = pd.DataFrame(hypothesis_rows)

    if not master_df.empty:
        master_df["is_pareto_2d"] = False
        master_df["is_pareto_3d"] = False
        for _, dev_grp in master_df.groupby("eval_device", dropna=False):
            p2 = compute_pareto_front(
                dev_grp,
                objectives=["error_rate_mean", "energy_per_1000_inferences_j_mean"],
            )
            p3 = compute_pareto_front(
                dev_grp,
                objectives=[
                    "error_rate_mean",
                    "energy_per_1000_inferences_j_mean",
                    "latency_ms_per_sample_mean",
                ],
            )
            master_df.loc[p2.index, "is_pareto_2d"] = p2["is_pareto_optimal"]
            master_df.loc[p3.index, "is_pareto_3d"] = p3["is_pareto_optimal"]

    return master_df, hypothesis_df


def _fmt_nstar(val: float) -> str:
    if val is None or np.isnan(val):
        return "∞"
    if val == 0.0:
        return "0"
    if val < 10_000:
        return f"{val:,.0f}".replace(",", ".")
    return f"{val:.2e}"


def format_master_tables_markdown(
    master_df: pd.DataFrame,
    hypothesis_df: pd.DataFrame,
) -> str:
    """Format publication-ready Spanish Markdown tables for Chapter 5 of the TFM."""
    sections: list[str] = [
        "# Tablas Estadísticas Definitivas — Fase 4 ($N = 5$ semillas)\n",
        "Significancia frente al baseline respectivo (`cuda`: `baseline_fp32`; `cpu`: `baseline_fp32_cpu`): "
        "`***` $p < 0{,}001$, `**` $p < 0{,}01$, `*` $p < 0{,}05$, `n.s.` no significativo.\n",
    ]

    for dev, title in [
        ("cuda", "## 1. Escenario GPU CUDA (NVIDIA GeForce GTX 1650)"),
        ("cpu", "## 2. Escenario CPU / Edge (AMD Ryzen 5 5600H)"),
    ]:
        sub = master_df[master_df["eval_device"] == dev]
        if sub.empty:
            continue
        sections.append(title + "\n")
        sections.append(
            "| Tratamiento | Top-1 Acc (%) | Disco (MB) | GFLOPs | Latencia (ms/img) | "
            "Energía (J / 1000 inf) | Δ% Energía | p-valor (E) | $N^*$ (medias) | Pareto 2D | Pareto 3D |"
        )
        sections.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for _, r in sub.iterrows():
            p_e = r["p_energy_rec"]
            p_str = "—" if pd.isna(p_e) else f"{p_e:.5f} ({r['sig_energy']})"
            d_e = r["delta_energy_per_1000_pct_mean"]
            d_str = f"{d_e:+.1f}%" if pd.notna(d_e) else "—"
            p2_str = "**Sí**" if bool(r["is_pareto_2d"]) else "No"
            p3_str = "**Sí**" if bool(r["is_pareto_3d"]) else "No"
            sections.append(
                f"| `{r['treatment_name']}` | "
                f"{r['top1_accuracy_mean']:.2f} ± {r['top1_accuracy_std']:.2f} | "
                f"{r['disk_size_mb']:.2f} | {r['gflops']:.3f} | "
                f"{r['latency_ms_per_sample_mean']:.3f} ± {r['latency_ms_per_sample_std']:.3f} | "
                f"{r['energy_per_1000_inferences_j_mean']:.2f} ± {r['energy_per_1000_inferences_j_std']:.2f} | "
                f"{d_str} | {p_str} | {_fmt_nstar(r['break_even_from_means'])} | {p2_str} | {p3_str} |"
            )
        sections.append("")

    if not hypothesis_df.empty:
        sections.append("## 3. Contrastes de Hipótesis Pareados (Shapiro-Wilk, t-Student y Wilcoxon)\n")
        sections.append(
            r"| Escenario | Tratamiento | Métrica | Diff ($\mu \pm \sigma$) | Shapiro $p$ | "
            "t-pareado $p$ | Wilcoxon $p$ | Test recomendado | Resultado |"
        )
        sections.append("| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for _, r in hypothesis_df.iterrows():
            if r["recommended_test"] == "baseline":
                continue
            sh_p = "—" if pd.isna(r["diff_shapiro_p"]) else f"{r['diff_shapiro_p']:.4f}"
            tp = "—" if pd.isna(r["t_p"]) else f"{r['t_p']:.5f}"
            wp = "—" if pd.isna(r["wilcoxon_p"]) else f"{r['wilcoxon_p']:.5f}"
            rec_p = "—" if pd.isna(r["recommended_p"]) else f"{r['recommended_p']:.5f}"
            sections.append(
                f"| `{r['eval_device']}` | `{r['treatment_name']}` | `{r['metric']}` | "
                f"{r['diff_mean']:+.3f} ± {r['diff_std']:.3f} | {sh_p} | {tp} | {wp} | "
                f"`{r['recommended_test']}` | {rec_p} (`{r['stars']}`) |"
            )
        sections.append("")

    return "\n".join(sections)
