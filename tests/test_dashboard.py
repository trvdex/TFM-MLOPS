"""Tests for Phase 4 Streamlit + Plotly dashboard helpers, charts, and AppTest."""

from __future__ import annotations

from pathlib import Path

from plotly.graph_objects import Figure
from streamlit.testing.v1 import AppTest

from app.dashboard import (
    build_breakeven_figure,
    build_metric_bars_figure,
    build_pareto_2d_figure,
    build_pareto_3d_figure,
    build_seed_distribution_figure,
    compute_production_simulation,
    load_dashboard_data,
)


def test_dashboard_data_and_simulation() -> None:
    raw_df, master_df, hyp_df = load_dashboard_data()
    assert len(raw_df) == 60
    assert len(master_df) == 12
    assert not hyp_df.empty

    sim_gpu = compute_production_simulation(
        master_df,
        device="cuda",
        treatment_name="prune_structured_l2_50",
        daily_inferences=100_000,
        horizon_days=90,
        carbon_intensity_g_per_kwh=150.0,
    )
    assert sim_gpu["net_saved_kwh"] > 0.0
    assert sim_gpu["co2e_saved_g"] > 0.0
    assert sim_gpu["break_even_days"] is not None and sim_gpu["break_even_days"] > 0.0

    sim_cpu = compute_production_simulation(
        master_df,
        device="cpu",
        treatment_name="quant_int8_static",
        daily_inferences=10_000,
        horizon_days=30,
    )
    assert sim_cpu["net_saved_pct"] > 60.0
    assert sim_cpu["break_even_days"] is not None and sim_cpu["break_even_days"] < 1.0

    sim_fp16 = compute_production_simulation(
        master_df,
        device="cuda",
        treatment_name="quant_fp16",
        daily_inferences=50_000,
        horizon_days=30,
    )
    assert sim_fp16["n_star"] is None
    assert sim_fp16["net_saved_kwh"] < 0.0


def test_dashboard_plotly_figures() -> None:
    raw_df, master_df, _ = load_dashboard_data()
    for dev in ("cuda", "cpu"):
        f2 = build_pareto_2d_figure(master_df, dev, gpu_baseline_ref_j=45.12 if dev == "cpu" else None)
        f3 = build_pareto_3d_figure(master_df, dev)
        fb = build_metric_bars_figure(
            master_df, dev, "energy_per_1000_inferences_j", "sig_energy", "Energy", "J"
        )
        fs = build_seed_distribution_figure(
            raw_df, dev, "energy_per_1000_inferences_j", "Seeds", "J"
        )
        fn = build_breakeven_figure(master_df, dev)
        for fig in (f2, f3, fb, fs, fn):
            assert isinstance(fig, Figure)
            assert len(fig.data) > 0


def test_streamlit_apptest_headless_runs_without_exceptions() -> None:
    dashboard_path = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
    at = AppTest.from_file(str(dashboard_path)).run(timeout=30)
    assert len(at.exception) == 0
    assert len(at.title) == 1
    assert len(at.metric) >= 4
