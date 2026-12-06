"""Generate Phase 4 statistical tables and 300 DPI publication figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.statistics import (
    aggregate_phase3_statistics,
    format_master_tables_markdown,
)

SHORT_LABELS = {
    "baseline_fp32": "Baseline FP32",
    "prune_unstructured_l1_30": "Prune L1 30%",
    "prune_unstructured_l1_50": "Prune L1 50%",
    "prune_structured_l2_30": "Prune L2 30%",
    "prune_structured_l2_50": "Prune L2 50%",
    "quant_fp16": "Quant FP16",
    "hybrid_prune50_fp16": "Prune L2 50% + FP16",
    "baseline_fp32_cpu": "Baseline FP32 (CPU)",
    "quant_int8_dynamic": "INT8 Dinámico",
    "quant_int8_static": "INT8 Estático",
    "hybrid_prune30_int8_static": "Prune 30% + INT8",
    "hybrid_prune50_int8_static": "Prune 50% + INT8",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
        }
    )


def _plot_pareto_scatter(
    sub: pd.DataFrame,
    out_path: Path,
    title: str,
    gpu_baseline_ref_j: float | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.6))

    pareto_pts = sub[sub["is_pareto_2d"]].sort_values("energy_per_1000_inferences_j_mean")
    if len(pareto_pts) >= 2:
        ax.plot(
            pareto_pts["energy_per_1000_inferences_j_mean"],
            pareto_pts["error_rate_mean"],
            color="#0f766e",
            linestyle="-",
            linewidth=2.0,
            alpha=0.85,
            label="Frontera de Pareto 2D",
            zorder=2,
        )

    for _, r in sub.iterrows():
        is_p = bool(r["is_pareto_2d"])
        color = "#0f766e" if is_p else ("#dc2626" if "fp16" in str(r["treatment_name"]) else "#64748b")
        marker = "D" if is_p else "o"
        size = 50.0 + float(r["disk_size_mb"]) * 7.5
        x = float(r["energy_per_1000_inferences_j_mean"])
        y = float(r["error_rate_mean"])
        xerr = float(r["energy_per_1000_inferences_j_std"])
        yerr = float(r["top1_accuracy_std"])

        ax.errorbar(
            x, y, xerr=xerr, yerr=yerr,
            fmt="none", ecolor=color, elinewidth=1.1, capsize=3, alpha=0.6, zorder=1
        )
        ax.scatter(
            x, y, s=size, c=color, marker=marker, edgecolors="white", linewidth=1.2, zorder=3
        )

        label = SHORT_LABELS.get(str(r["treatment_name"]), str(r["treatment_name"]))
        dx, dy = 6, 6
        if str(r["treatment_name"]) == "prune_unstructured_l1_30":
            dx, dy = 6, -14
        elif str(r["treatment_name"]) == "prune_unstructured_l1_50":
            dx, dy = -68, 8
        elif str(r["treatment_name"]) == "quant_fp16":
            dx, dy = -92, 10
        elif str(r["treatment_name"]) == "quant_int8_dynamic":
            dx, dy = -90, -15
        elif str(r["treatment_name"]) == "hybrid_prune50_int8_static":
            dx, dy = 8, -12

        ax.annotate(
            f"{label}\n({r['disk_size_mb']:.1f} MB)",
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold" if is_p else "normal",
            color="#0f172a",
        )

    if gpu_baseline_ref_j is not None:
        ax.axvline(
            gpu_baseline_ref_j,
            color="#2563eb",
            linestyle=":",
            linewidth=1.8,
            label=f"Baseline GPU GTX 1650 ({gpu_baseline_ref_j:.1f} J/1000 inf)",
        )

    ax.set_title(title)
    ax.set_xlabel("Energía de inferencia por 1.000 predicciones (J)  [media ± σ, N=5]")
    ax.set_ylabel("Tasa de error predictivo: 100 - Accuracy (%)")
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_energy_latency_bars(master_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.8))

    configs = [
        ("cuda", "energy_per_1000_inferences_j", "sig_energy", "Escenario GPU (GTX 1650) — Energía / 1000 inf (J)", "Energía (J)"),
        ("cuda", "latency_ms_per_sample", "sig_latency", "Escenario GPU (GTX 1650) — Latencia por muestra (ms)", "Latencia (ms)"),
        ("cpu", "energy_per_1000_inferences_j", "sig_energy", "Escenario CPU (Ryzen 5 5600H) — Energía / 1000 inf (J)", "Energía (J)"),
        ("cpu", "latency_ms_per_sample", "sig_latency", "Escenario CPU (Ryzen 5 5600H) — Latencia por muestra (ms)", "Latencia (ms)"),
    ]

    for ax, (dev, metric, sig_col, title, ylabel) in zip(axes.flat, configs):
        sub = master_df[master_df["eval_device"] == dev].copy()
        labels = [SHORT_LABELS.get(str(t), str(t)) for t in sub["treatment_name"]]
        means = sub[f"{metric}_mean"].to_numpy()
        cis = sub[f"{metric}_ci95"].to_numpy()
        sigs = list(sub[sig_col])

        colors = []
        for t, p_opt in zip(sub["treatment_name"], sub["is_pareto_3d"]):
            if "baseline" in str(t):
                colors.append("#334155")
            elif bool(p_opt):
                colors.append("#0f766e")
            elif "fp16" in str(t):
                colors.append("#dc2626")
            else:
                colors.append("#94a3b8")

        x_pos = np.arange(len(labels))
        bars = ax.bar(x_pos, means, yerr=cis, capsize=4, color=colors, edgecolor="#1e293b", linewidth=0.7)
        y_max = float(np.max(means + cis)) if len(means) else 1.0
        ax.set_ylim(0, y_max * 1.18)

        for bar, val, ci, sig in zip(bars, means, cis, sigs):
            tag = f"{val:.2f}\n({sig})" if sig != "—" else f"{val:.2f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + ci + y_max * 0.02,
                tag,
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

        ax.set_title(title, fontsize=10.5)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)

    fig.suptitle(
        "Comparativa Energética y Temporal por Tratamiento (Media ± IC 95 %, N = 5 semillas)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path)
    plt.close(fig)


def _plot_breakeven_curves(master_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.3))
    n_grid = np.logspace(2, 8, 400)

    panels = [
        (
            axes[0],
            "cuda",
            "baseline_fp32",
            ["baseline_fp32", "prune_structured_l2_30", "prune_structured_l2_50"],
            "Amortización energética en GPU (GTX 1650)",
        ),
        (
            axes[1],
            "cpu",
            "baseline_fp32_cpu",
            [
                "baseline_fp32_cpu",
                "quant_int8_static",
                "hybrid_prune30_int8_static",
                "hybrid_prune50_int8_static",
            ],
            "Amortización energética en CPU (Ryzen 5 5600H)",
        ),
    ]
    palette = ["#334155", "#0284c7", "#0f766e", "#7c3aed"]

    for ax, dev, base_name, names, title in panels:
        sub = master_df[master_df["eval_device"] == dev].set_index("treatment_name")
        base_e_inf = float(sub.loc[base_name, "energy_per_1000_inferences_j_mean"]) / 1000.0

        for idx, tname in enumerate(names):
            if tname not in sub.index:
                continue
            r = sub.loc[tname]
            opt_j = float(r["optimization_energy_j_mean"]) if tname != base_name else 0.0
            e_inf = float(r["energy_per_1000_inferences_j_mean"]) / 1000.0
            total_e = opt_j + n_grid * e_inf
            label = SHORT_LABELS.get(tname, tname)
            nstar = r["break_even_from_means"]
            if tname != base_name and pd.notna(nstar) and float(nstar) > 0:
                label = f"{label} (N*≈{nstar:.2e})"
                if 1e2 <= float(nstar) <= 1e8:
                    y_cross = float(nstar) * base_e_inf
                    ax.scatter([float(nstar)], [y_cross], color=palette[idx % len(palette)], s=55, zorder=5)

            ax.loglog(n_grid, total_e, linewidth=2.1, color=palette[idx % len(palette)], label=label)

        ax.set_title(title)
        ax.set_xlabel("Volumen acumulado de predicciones en producción (N)")
        ax.set_ylabel("Energía acumulada total: ΔE_opt + N·e_inf (J)")
        ax.legend(loc="upper left", fontsize=8.2, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_phase4_report(
    input_csv: str | Path = "results/phase3_gtx1650/summary.csv",
    output_dir: str | Path = "results/phase4_analysis",
) -> dict[str, Path]:
    """Generate all Phase 4 statistical CSV/MD tables and 300 DPI figures."""
    _configure_style()
    in_path = Path(input_csv)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path)
    master_df, hypothesis_df = aggregate_phase3_statistics(df)

    all_csv = out_dir / "master_table_all.csv"
    cuda_csv = out_dir / "master_table_cuda.csv"
    cpu_csv = out_dir / "master_table_cpu.csv"
    hyp_csv = out_dir / "hypothesis_tests.csv"
    tables_md = out_dir / "phase4_tables.md"

    master_df.to_csv(all_csv, index=False)
    master_df[master_df["eval_device"] == "cuda"].to_csv(cuda_csv, index=False)
    master_df[master_df["eval_device"] == "cpu"].to_csv(cpu_csv, index=False)
    hypothesis_df.to_csv(hyp_csv, index=False)
    tables_md.write_text(format_master_tables_markdown(master_df, hypothesis_df), encoding="utf-8")

    fig1 = out_dir / "fig1_pareto_gpu_cuda.png"
    fig2 = out_dir / "fig2_pareto_cpu_edge.png"
    fig3 = out_dir / "fig3_energy_latency_comparison.png"
    fig4 = out_dir / "fig4_breakeven_amortization.png"

    cuda_sub = master_df[master_df["eval_device"] == "cuda"]
    cpu_sub = master_df[master_df["eval_device"] == "cpu"]
    gpu_base_j = (
        float(cuda_sub[cuda_sub["treatment_name"] == "baseline_fp32"]["energy_per_1000_inferences_j_mean"].iloc[0])
        if not cuda_sub.empty
        else None
    )

    if not cuda_sub.empty:
        _plot_pareto_scatter(
            cuda_sub,
            fig1,
            "Frontera de Pareto 2D — Escenario GPU (NVIDIA GTX 1650, N = 5)",
        )
    if not cpu_sub.empty:
        _plot_pareto_scatter(
            cpu_sub,
            fig2,
            "Frontera de Pareto 2D — Escenario CPU / Edge (Ryzen 5 5600H, N = 5)",
            gpu_baseline_ref_j=gpu_base_j,
        )
    _plot_energy_latency_bars(master_df, fig3)
    _plot_breakeven_curves(master_df, fig4)

    return {
        "master_table_all": all_csv,
        "master_table_cuda": cuda_csv,
        "master_table_cpu": cpu_csv,
        "hypothesis_tests": hyp_csv,
        "phase4_tables_md": tables_md,
        "fig1_pareto_gpu_cuda": fig1,
        "fig2_pareto_cpu_edge": fig2,
        "fig3_energy_latency_comparison": fig3,
        "fig4_breakeven_amortization": fig4,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 4 statistical report and charts.")
    parser.add_argument(
        "--input",
        type=str,
        default="results/phase3_gtx1650/summary.csv",
        help="Path to consolidated Phase 3 summary CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/phase4_analysis",
        help="Directory to write Phase 4 tables and 300 DPI PNG charts.",
    )
    args = parser.parse_args()
    outputs = generate_phase4_report(args.input, args.output_dir)
    print("=== Phase 4 Report Generated ===")
    for name, path in outputs.items():
        print(f" - {name}: {path}")


if __name__ == "__main__":
    main()
