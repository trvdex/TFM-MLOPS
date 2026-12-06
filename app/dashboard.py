"""Interactive Phase 4 Dashboard (OE6): Pareto frontier, N=5 statistics, and N* simulator."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis.multicriteria import compute_break_even_inferences
from src.analysis.statistics import aggregate_phase3_statistics

DEFAULT_RAW_CSV = REPO_ROOT / "results" / "phase3_gtx1650" / "summary.csv"
DEFAULT_MASTER_CSV = REPO_ROOT / "results" / "phase4_analysis" / "master_table_all.csv"
DEFAULT_HYP_CSV = REPO_ROOT / "results" / "phase4_analysis" / "hypothesis_tests.csv"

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


def load_dashboard_data(
    raw_csv: str | Path = DEFAULT_RAW_CSV,
    master_csv: str | Path = DEFAULT_MASTER_CSV,
    hyp_csv: str | Path = DEFAULT_HYP_CSV,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load consolidated Phase 3 runs and Phase 4 statistical summaries."""
    raw_path = Path(raw_csv)
    if not raw_path.is_file():
        raise FileNotFoundError(f"Phase 3 dataset not found: {raw_path}")
    raw_df = pd.read_csv(raw_path)

    m_path = Path(master_csv)
    h_path = Path(hyp_csv)
    if m_path.is_file() and h_path.is_file():
        master_df = pd.read_csv(m_path)
        hyp_df = pd.read_csv(h_path)
    else:
        master_df, hyp_df = aggregate_phase3_statistics(raw_df)

    return raw_df, master_df, hyp_df


def compute_production_simulation(
    master_df: pd.DataFrame,
    device: str,
    treatment_name: str,
    daily_inferences: int,
    horizon_days: int,
    carbon_intensity_g_per_kwh: float = 150.0,
) -> dict[str, Any]:
    """Simulate cumulative production energy, CO2e savings, and break-even days."""
    sub = master_df[master_df["eval_device"] == device].set_index("treatment_name")
    base_name = "baseline_fp32" if device == "cuda" else "baseline_fp32_cpu"
    if base_name not in sub.index or treatment_name not in sub.index:
        raise KeyError(f"Treatment '{treatment_name}' or baseline '{base_name}' missing for {device}.")

    base_row = sub.loc[base_name]
    comp_row = sub.loc[treatment_name]

    e_base_inf_j = float(base_row["energy_per_1000_inferences_j_mean"]) / 1000.0
    e_comp_inf_j = float(comp_row["energy_per_1000_inferences_j_mean"]) / 1000.0
    opt_energy_j = float(comp_row.get("optimization_energy_j_mean", 0.0) or 0.0)
    if treatment_name == base_name:
        opt_energy_j = 0.0

    total_inferences = int(daily_inferences) * int(horizon_days)
    base_total_j = total_inferences * e_base_inf_j
    comp_total_j = opt_energy_j + total_inferences * e_comp_inf_j
    net_saved_j = base_total_j - comp_total_j

    base_total_kwh = base_total_j / 3_600_000.0
    comp_total_kwh = comp_total_j / 3_600_000.0
    net_saved_kwh = net_saved_j / 3_600_000.0
    net_saved_pct = (net_saved_j / base_total_j * 100.0) if base_total_j > 0 else 0.0
    co2e_saved_g = net_saved_kwh * float(carbon_intensity_g_per_kwh)

    n_star = compute_break_even_inferences(opt_energy_j, e_base_inf_j, e_comp_inf_j)
    break_even_days = (
        float(n_star) / float(daily_inferences)
        if (n_star is not None and daily_inferences > 0)
        else None
    )

    return {
        "device": device,
        "treatment_name": treatment_name,
        "total_inferences": total_inferences,
        "optimization_energy_j": opt_energy_j,
        "base_total_kwh": base_total_kwh,
        "comp_total_kwh": comp_total_kwh,
        "net_saved_kwh": net_saved_kwh,
        "net_saved_pct": net_saved_pct,
        "co2e_saved_g": co2e_saved_g,
        "co2e_saved_kg": co2e_saved_g / 1000.0,
        "n_star": n_star,
        "break_even_days": break_even_days,
    }


def build_pareto_2d_figure(
    master_df: pd.DataFrame,
    device: str,
    gpu_baseline_ref_j: float | None = None,
) -> go.Figure:
    """Build interactive 2D Pareto scatter (Energy J/1000 inf vs Error %)."""
    sub = master_df[master_df["eval_device"] == device].copy()
    fig = go.Figure()

    pareto_pts = sub[sub["is_pareto_2d"].astype(bool)].sort_values(
        "energy_per_1000_inferences_j_mean"
    )
    if len(pareto_pts) >= 2:
        fig.add_trace(
            go.Scatter(
                x=pareto_pts["energy_per_1000_inferences_j_mean"],
                y=pareto_pts["error_rate_mean"],
                mode="lines",
                name="Frontera de Pareto 2D",
                line={"color": "#0f766e", "width": 2.5},
                hoverinfo="skip",
            )
        )

    for is_p, group_label, color, symbol in [
        (True, "Óptimo de Pareto", "#0f766e", "diamond"),
        (False, "Dominado", "#64748b", "circle"),
    ]:
        pts = sub[sub["is_pareto_2d"].astype(bool) == is_p]
        if pts.empty:
            continue
        labels = [SHORT_LABELS.get(str(t), str(t)) for t in pts["treatment_name"]]
        sizes = 12.0 + pts["disk_size_mb"].astype(float) * 0.65
        fig.add_trace(
            go.Scatter(
                x=pts["energy_per_1000_inferences_j_mean"],
                y=pts["error_rate_mean"],
                error_x={
                    "type": "data",
                    "array": pts["energy_per_1000_inferences_j_std"],
                    "visible": True,
                },
                error_y={
                    "type": "data",
                    "array": pts["top1_accuracy_std"],
                    "visible": True,
                },
                mode="markers+text",
                text=labels,
                textposition="top center",
                name=group_label,
                marker={
                    "size": sizes,
                    "color": color,
                    "symbol": symbol,
                    "line": {"width": 1.2, "color": "white"},
                },
                customdata=np.stack(
                    [
                        pts["top1_accuracy_mean"],
                        pts["disk_size_mb"],
                        pts["latency_ms_per_sample_mean"],
                        pts["gflops"],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "Energía: %{x:.2f} J/1000 inf<br>"
                    "Error: %{y:.2f}% (Acc: %{customdata[0]:.2f}%)<br>"
                    "Tamaño: %{customdata[1]:.2f} MB<br>"
                    "Latencia: %{customdata[2]:.3f} ms/img<br>"
                    "GFLOPs: %{customdata[3]:.3f}<extra></extra>"
                ),
            )
        )

    if gpu_baseline_ref_j is not None:
        fig.add_vline(
            x=gpu_baseline_ref_j,
            line_dash="dot",
            line_color="#2563eb",
            annotation_text=f"Baseline GPU GTX 1650 ({gpu_baseline_ref_j:.1f} J)",
            annotation_position="top right",
        )

    fig.update_layout(
        title=f"Frontera de Pareto 2D — Escenario {device.upper()} (media ± σ, N=5)",
        xaxis_title="Energía por 1.000 inferencias (J)",
        yaxis_title="Tasa de error: 100 - Accuracy (%)",
        height=540,
        template="plotly_white",
    )
    return fig


def build_pareto_3d_figure(master_df: pd.DataFrame, device: str) -> go.Figure:
    """Build interactive 3D Pareto scatter (Energy, Latency, Error %)."""
    sub = master_df[master_df["eval_device"] == device].copy()
    fig = go.Figure()

    for is_p, group_label, color, symbol in [
        (True, "Pareto 3D", "#14b8a6", "diamond"),
        (False, "Dominado", "#f59e0b", "circle"),
    ]:
        pts = sub[sub["is_pareto_3d"].astype(bool) == is_p]
        if pts.empty:
            continue
        labels = [SHORT_LABELS.get(str(t), str(t)) for t in pts["treatment_name"]]
        fig.add_trace(
            go.Scatter3d(
                x=pts["energy_per_1000_inferences_j_mean"],
                y=pts["latency_ms_per_sample_mean"],
                z=pts["error_rate_mean"],
                mode="markers+text",
                text=labels,
                textposition="top center",
                textfont={"size": 11},
                name=group_label,
                marker={
                    "size": 8.0 + pts["disk_size_mb"].astype(float) * 0.24,
                    "color": color,
                    "symbol": symbol,
                    "line": {"width": 1.2, "color": "#ffffff"},
                },
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "Energía: %{x:.2f} J/1000 inf<br>"
                    "Latencia: %{y:.3f} ms<br>"
                    "Error: %{z:.2f}%<extra></extra>"
                ),
            )
        )

    axis_style = {
        "showbackground": False,
        "showgrid": True,
        "gridcolor": "#475569",
        "gridwidth": 1,
        "showline": True,
        "linecolor": "#64748b",
        "linewidth": 2,
        "zeroline": False,
        "showspikes": False,
    }
    fig.update_layout(
        title=f"Frontera de Pareto 3D — Escenario {device.upper()}",
        paper_bgcolor="rgba(0, 0, 0, 0)",
        scene={
            "bgcolor": "rgba(0, 0, 0, 0)",
            "aspectmode": "cube",
            "xaxis": {**axis_style, "title": "Energía (J / 1000 inf)"},
            "yaxis": {**axis_style, "title": "Latencia (ms / muestra)"},
            "zaxis": {**axis_style, "title": "Error (%)"},
            "camera": {"eye": {"x": 1.65, "y": -1.65, "z": 1.0}},
        },
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 0.0},
        height=660,
        margin={"l": 12, "r": 12, "t": 55, "b": 12},
    )
    return fig


def build_metric_bars_figure(
    master_df: pd.DataFrame,
    device: str,
    metric_base: str,
    sig_col: str,
    title: str,
    y_label: str,
) -> go.Figure:
    """Build bar chart with 95% CI error bars and significance annotations."""
    sub = master_df[master_df["eval_device"] == device].copy()
    labels = [SHORT_LABELS.get(str(t), str(t)) for t in sub["treatment_name"]]
    means = sub[f"{metric_base}_mean"]
    cis = sub[f"{metric_base}_ci95"]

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

    text_vals = [
        f"{m:.2f} ({s})" if s != "—" else f"{m:.2f}"
        for m, s in zip(means, sub[sig_col])
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=means,
                error_y={"type": "data", "array": cis, "visible": True},
                marker_color=colors,
                text=text_vals,
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=title,
        yaxis_title=y_label,
        xaxis_tickangle=-20,
        height=440,
        template="plotly_white",
    )
    return fig


def _treatment_color(name: str) -> str:
    """Return high-contrast semantic color for a treatment across dark/light themes."""
    if "baseline" in name:
        return "#38bdf8"
    if "fp16" in name:
        return "#f87171"
    if "structured" in name or "int8_static" in name:
        return "#14b8a6"
    return "#f59e0b"


def build_seed_distribution_figure(
    raw_df: pd.DataFrame,
    device: str,
    metric_col: str,
    title: str,
    y_label: str,
    faceted: bool = True,
) -> go.Figure:
    """Build boxplot showing seed-to-seed variance across all N=5 replicates."""
    sub = raw_df[raw_df["eval_device"] == device].copy()
    groups = [(str(tname), grp) for tname, grp in sub.groupby("treatment_name", sort=False)]
    if not groups:
        return go.Figure()

    if not faceted:
        fig = go.Figure()
        for tname, grp in groups:
            short_label = SHORT_LABELS.get(tname, tname)
            color = _treatment_color(tname)
            vals = grp[metric_col].astype(float)
            box_kwargs: dict[str, Any] = {
                "y": vals,
                "name": short_label,
                "boxpoints": "all",
                "jitter": 0.28,
                "pointpos": -1.5,
                "boxmean": True,
                "marker": {"size": 7, "color": color, "line": {"width": 1, "color": "#ffffff"}},
                "line": {"color": color, "width": 2},
            }
            if "seed" in grp.columns:
                box_kwargs["customdata"] = grp["seed"]
                box_kwargs["hovertemplate"] = (
                    f"<b>{short_label}</b><br>Semilla %{{customdata}}<br>"
                    f"{y_label}: %{{y:.3f}}<extra></extra>"
                )
            fig.add_trace(go.Box(**box_kwargs))

        use_log = bool((sub[metric_col].astype(float) > 0).all())
        fig.update_layout(
            title=title,
            yaxis_title=y_label,
            yaxis_type="log" if use_log else "linear",
            xaxis_tickangle=-20,
            showlegend=False,
            height=450,
            template="plotly_white",
        )
        return fig

    n = len(groups)
    if n <= 4:
        rows, cols, height = 1, n, 400
    elif n in (5, 6):
        rows, cols, height = 2, 3, 560
    else:
        rows, cols, height = math.ceil(n / 4), 4, 580

    subplot_titles: list[str] = []
    for tname, grp in groups:
        vals = grp[metric_col].astype(float)
        mean_val = float(vals.mean())
        std_val = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        fmt = ".3f" if abs(mean_val) < 10 else ".2f"
        short_label = SHORT_LABELS.get(tname, tname)
        subplot_titles.append(f"{short_label} (σ={std_val:{fmt}})")

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=0.09,
        vertical_spacing=0.20 if rows > 1 else 0.1,
    )

    for idx, (tname, grp) in enumerate(groups):
        r = idx // cols + 1
        c = idx % cols + 1
        short_label = SHORT_LABELS.get(tname, tname)
        color = _treatment_color(tname)
        vals = grp[metric_col].astype(float)

        box_kwargs = {
            "y": vals,
            "name": short_label,
            "boxpoints": "all",
            "jitter": 0.3,
            "pointpos": -1.5,
            "boxmean": True,
            "marker": {"size": 7, "color": color, "line": {"width": 1, "color": "#ffffff"}},
            "line": {"color": color, "width": 2},
        }
        if "seed" in grp.columns:
            box_kwargs["customdata"] = grp["seed"]
            box_kwargs["hovertemplate"] = (
                f"<b>{short_label}</b><br>Semilla %{{customdata}}<br>"
                f"{y_label}: %{{y:.3f}}<extra></extra>"
            )
        fig.add_trace(go.Box(**box_kwargs), row=r, col=c)

        ymin, ymax = float(vals.min()), float(vals.max())
        span = max(ymax - ymin, abs(ymin) * 0.02, 1e-3)
        pad = span * 0.30
        fig.update_yaxes(range=[ymin - pad, ymax + pad], row=r, col=c)
        fig.update_xaxes(showticklabels=False, row=r, col=c)
        if c == 1:
            fig.update_yaxes(title_text=y_label, row=r, col=c)

    fig.update_layout(
        title=title,
        showlegend=False,
        height=height,
        margin={"l": 60, "r": 20, "t": 75, "b": 25},
        template="plotly_white",
    )
    return fig


def build_breakeven_figure(
    master_df: pd.DataFrame,
    device: str,
    selected_treatments: list[str] | None = None,
) -> go.Figure:
    """Build interactive log-log cumulative energy break-even curves."""
    sub = master_df[master_df["eval_device"] == device].set_index("treatment_name")
    base_name = "baseline_fp32" if device == "cuda" else "baseline_fp32_cpu"
    n_grid = np.logspace(2, 8, 250)

    if selected_treatments is None:
        selected_treatments = list(sub.index)
    if base_name in sub.index and base_name not in selected_treatments:
        selected_treatments = [base_name, *selected_treatments]

    fig = go.Figure()
    base_e_inf = float(sub.loc[base_name, "energy_per_1000_inferences_j_mean"]) / 1000.0

    for tname in selected_treatments:
        if tname not in sub.index:
            continue
        r = sub.loc[tname]
        opt_j = 0.0 if tname == base_name else float(r["optimization_energy_j_mean"])
        e_inf = float(r["energy_per_1000_inferences_j_mean"]) / 1000.0
        total_j = opt_j + n_grid * e_inf
        nstar = r["break_even_from_means"]

        label = SHORT_LABELS.get(tname, tname)
        if tname != base_name and pd.notna(nstar) and float(nstar) > 0:
            label = f"{label} (N* ≈ {float(nstar):.2e})"

        fig.add_trace(
            go.Scatter(
                x=n_grid,
                y=total_j,
                mode="lines",
                name=label,
                line={"width": 3.0 if tname == base_name else 2.2},
            )
        )

        if tname != base_name and pd.notna(nstar) and 1e2 <= float(nstar) <= 1e8:
            fig.add_trace(
                go.Scatter(
                    x=[float(nstar)],
                    y=[float(nstar) * base_e_inf],
                    mode="markers",
                    name=f"Cruce {SHORT_LABELS.get(tname, tname)}",
                    marker={"size": 10, "symbol": "x"},
                    showlegend=False,
                )
            )

    fig.update_layout(
        title=f"Curvas de Amortización Energética (ΔE_opt + N·e_inf) — {device.upper()}",
        xaxis_title="Volumen acumulado de predicciones (N)",
        yaxis_title="Energía total acumulada (J)",
        xaxis_type="log",
        yaxis_type="log",
        height=470,
        template="plotly_white",
    )
    return fig


def render_dashboard() -> None:
    """Render the complete Streamlit interactive Phase 4 dashboard."""
    st.set_page_config(
        page_title="TFM Green AI MLOps — Dashboard Multicriterio (OE6)",
        page_icon="🌿",
        layout="wide",
    )

    raw_df, master_df, hyp_df = load_dashboard_data()

    st.title("Hacia una IA más Sostenible — Dashboard Multicriterio (Fase 4 / OE6)")
    st.caption(
        "ResNet-18 sobre CIFAR-10 | N = 5 semillas independientes (42, 123, 456, 789, 1024) | "
        "Estación local controlada (NVIDIA GTX 1650 + AMD Ryzen 5 5600H)"
    )

    with st.sidebar:
        st.header("Configuración del análisis")
        scenario_label = st.radio(
            "Escenario hardware",
            options=["GPU CUDA (GTX 1650)", "CPU / Edge (Ryzen 5 5600H)"],
        )
        device = "cuda" if "GPU" in scenario_label else "cpu"

        dev_master = master_df[master_df["eval_device"] == device]
        all_treatments = list(dev_master["treatment_name"])
        selected_treatments = st.multiselect(
            "Tratamientos visibles",
            options=all_treatments,
            default=all_treatments,
            format_func=lambda t: SHORT_LABELS.get(t, t),
        )
        if not selected_treatments:
            selected_treatments = all_treatments

        st.divider()
        st.subheader("Simulador de Producción y CO₂e")
        carbon_intensity = st.slider(
            "Intensidad de carbono I_red (gCO₂e / kWh)",
            min_value=20.0,
            max_value=600.0,
            value=150.0,
            step=10.0,
        )
        comp_choices = [t for t in all_treatments if "baseline" not in t]
        default_idx = len(comp_choices) - 1 if comp_choices else 0
        sim_treatment = st.selectbox(
            "Modelo comprimido a simular",
            options=comp_choices,
            index=default_idx,
            format_func=lambda t: SHORT_LABELS.get(t, t),
        )
        daily_inferences = st.number_input(
            "Predicciones diarias en producción",
            min_value=100,
            max_value=10_000_000,
            value=50_000,
            step=5_000,
        )
        horizon_days = st.slider("Horizonte temporal (días)", min_value=1, max_value=365, value=90)

    filtered_master = master_df[
        (master_df["eval_device"] != device)
        | (master_df["treatment_name"].isin(selected_treatments))
    ].copy()
    filtered_raw = raw_df[
        (raw_df["eval_device"] != device)
        | (raw_df["treatment_name"].isin(selected_treatments))
    ].copy()

    # KPI Row
    dev_sub = filtered_master[filtered_master["eval_device"] == device]
    best_saving = float((-dev_sub["delta_energy_per_1000_pct_mean"]).max())
    max_disk = float(dev_sub["disk_size_mb"].max())
    min_disk = float(dev_sub["disk_size_mb"].min())
    comp_ratio = max_disk / max(1e-6, min_disk)
    pareto_acc = float(dev_sub[dev_sub["is_pareto_3d"].astype(bool)]["top1_accuracy_mean"].max())

    gpu_e = float(
        master_df[
            (master_df["eval_device"] == "cuda") & (master_df["treatment_name"] == "baseline_fp32")
        ]["energy_per_1000_inferences_j_mean"].iloc[0]
    )
    cpu_hybrid_e = float(
        master_df[
            (master_df["eval_device"] == "cpu")
            & (master_df["treatment_name"] == "hybrid_prune50_int8_static")
        ]["energy_per_1000_inferences_j_mean"].iloc[0]
    )
    cpu_vs_gpu_pct = ((cpu_hybrid_e - gpu_e) / gpu_e) * 100.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Máximo ahorro energético ({device.upper()})", f"{best_saving:.1f}%")
    k2.metric("Compactación máxima en disco", f"{comp_ratio:.1f}× ({min_disk:.2f} MB)")
    k3.metric("Mejor exactitud Pareto", f"{pareto_acc:.2f}%")
    k4.metric("CPU híbrida 50%+INT8 vs GPU base", f"{cpu_vs_gpu_pct:.1f}% energía")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Frontera de Pareto (2D / 3D)",
            "Energía, Latencia y Réplicas N=5",
            "Amortización N* y Simulador CO₂e",
            "Tablas Maestras y Contrastes",
            "Síntesis de Hallazgos (TFM)",
        ]
    )

    with tab1:
        ref_j = gpu_e if device == "cpu" else None
        st.plotly_chart(
            build_pareto_2d_figure(filtered_master, device, gpu_baseline_ref_j=ref_j),
            use_container_width=True,
        )
        st.divider()
        st.plotly_chart(
            build_pareto_3d_figure(filtered_master, device),
            use_container_width=True,
        )

    with tab2:
        b1, b2 = st.columns(2)
        with b1:
            st.plotly_chart(
                build_metric_bars_figure(
                    filtered_master,
                    device,
                    "energy_per_1000_inferences_j",
                    "sig_energy",
                    f"Energía por 1.000 inferencias — {device.upper()} (Media ± IC 95%)",
                    "Energía (J)",
                ),
                use_container_width=True,
            )
        with b2:
            st.plotly_chart(
                build_metric_bars_figure(
                    filtered_master,
                    device,
                    "latency_ms_per_sample",
                    "sig_latency",
                    f"Latencia por muestra — {device.upper()} (Media ± IC 95%)",
                    "Latencia (ms)",
                ),
                use_container_width=True,
            )
        d1, d2 = st.columns([1.2, 1.8])
        metric_options = {
            "Energía (J / 1000 inf)": ("energy_per_1000_inferences_j", "Energía (J / 1000 inf)"),
            "Latencia (ms / muestra)": ("latency_ms_per_sample", "Latencia (ms / muestra)"),
            "Exactitud Top-1 (%)": ("top1_accuracy", "Exactitud Top-1 (%)"),
        }
        with d1:
            metric_choice = st.selectbox(
                "Métrica de réplicas (N = 5)",
                options=list(metric_options.keys()),
            )
        with d2:
            view_mode = st.radio(
                "Modo de visualización",
                options=[
                    "Paneles independientes (escala propia)",
                    "Escala logarítmica compartida",
                ],
                horizontal=True,
            )
        seed_col, seed_ylabel = metric_options[metric_choice]
        st.plotly_chart(
            build_seed_distribution_figure(
                filtered_raw,
                device,
                seed_col,
                f"Distribución entre las 5 semillas (42–1024) — {metric_choice} ({device.upper()})",
                seed_ylabel,
                faceted=view_mode.startswith("Paneles"),
            ),
            use_container_width=True,
        )

    with tab3:
        st.plotly_chart(
            build_breakeven_figure(filtered_master, device, selected_treatments=selected_treatments),
            use_container_width=True,
        )
        if comp_choices:
            sim = compute_production_simulation(
                master_df,
                device=device,
                treatment_name=sim_treatment,
                daily_inferences=int(daily_inferences),
                horizon_days=int(horizon_days),
                carbon_intensity_g_per_kwh=float(carbon_intensity),
            )
            st.subheader(
                f"Simulación: {SHORT_LABELS.get(sim_treatment, sim_treatment)} "
                f"({sim['total_inferences']:,} inferencias en {horizon_days} días)"
            )
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Ahorro neto de energía", f"{sim['net_saved_kwh']:.4f} kWh", f"{sim['net_saved_pct']:+.1f}%")
            s2.metric("Emisiones evitadas", f"{sim['co2e_saved_g']:.2f} gCO₂e")
            s3.metric(
                "Umbral N* (inferencias)",
                "∞ (no amortiza)" if sim["n_star"] is None else f"{sim['n_star']:,.0f}",
            )
            s4.metric(
                "Días para amortizar",
                "—" if sim["break_even_days"] is None else f"{sim['break_even_days']:.1f} días",
            )

    with tab4:
        st.subheader(f"Tabla Maestra Agregada — {device.upper()} (N = 5)")
        show_cols = [
            "treatment_name",
            "top1_accuracy_mean",
            "top1_accuracy_std",
            "disk_size_mb",
            "gflops",
            "latency_ms_per_sample_mean",
            "energy_per_1000_inferences_j_mean",
            "energy_per_1000_inferences_j_std",
            "delta_energy_per_1000_pct_mean",
            "p_energy_rec",
            "sig_energy",
            "break_even_from_means",
            "is_pareto_2d",
            "is_pareto_3d",
        ]
        st.dataframe(dev_sub[show_cols], use_container_width=True)
        st.download_button(
            "Descargar Tabla Maestra CSV",
            data=master_df.to_csv(index=False).encode("utf-8"),
            file_name="master_table_all.csv",
            mime="text/csv",
        )

        st.subheader("Contrastes de Hipótesis Pareados (Shapiro-Wilk + t-Student / Wilcoxon)")
        dev_hyp = hyp_df[
            (hyp_df["eval_device"] == device)
            & (hyp_df["treatment_name"].isin(selected_treatments))
            & (hyp_df["recommended_test"] != "baseline")
        ]
        st.dataframe(dev_hyp, use_container_width=True)

    with tab5:
        st.markdown(
            """
### Conclusiones clave respaldadas estadísticamente ($N = 5$ semillas)

1. **Poda no estructurada vs. poda estructurada física en GPU**:
   * `prune_unstructured_l1_30/50` reducen parámetros activos en memoria dispersa, pero no logran ahorro energético significativo ($p = 0{,}067$ y $p = 0{,}625$).
   * `prune_structured_l2_50` compacta físicamente los tensores reduciendo tamaño y GFLOPs un **-75 %**, energía en GTX 1650 un **-47,5 %** ($p = 0{,}00004$) y latencia un **-36,4 %** ($p < 0{,}00001$), amortizando el *fine-tuning* en ~`2,41 M` de inferencias.
2. **Paradoja hardware de `FP16` (Tesla T4 vs. GTX 1650)**:
   * En Tesla T4 (con Tensor Cores), `quant_fp16` ahorró un **-29,5 %** de energía en Fase 2; en la GTX 1650 (Turing TU117 sin Tensor Cores), casi triplica energía (**+192,1 %**, $p = 0{,}00002$) y latencia (**+243,7 %**).
3. **Superioridad de `INT8` estático y modelos híbridos en CPU/Edge**:
   * `quant_int8_dynamic` no aporta ahorro en CNNs ($+1{,}3\\,\\%$, $p = 0{,}198$).
   * `quant_int8_static` reduce **4×** el peso (`10,78 MB`), **-66,8 %** la energía ($p < 0{,}00001$) y amortiza en **~1.235 inferencias**.
   * `hybrid_prune50_int8_static` en CPU (`29,63 J/1000 inf`, `2,75 MB`, `0,790 ms`) consume un **34,3 % menos energía** que el modelo original `baseline_fp32` en la GPU dedicada GTX 1650 (`45,12 J/1000 inf`).
"""
        )


if __name__ == "__main__":
    render_dashboard()
