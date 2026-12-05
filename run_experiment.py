"""CLI entry point for running reproducible TFM Green AI MLOps experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline.runner import run_experiment_suite
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TFM Green AI MLOps - Automated energy, carbon, and compression pipeline."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phase1_smoke.yaml",
        help="Path to YAML experiment configuration file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional single seed override.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Optional comma-separated list of seeds (e.g. '42,123').",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing summary.json and cached baseline checkpoints.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override ('auto', 'cpu', 'cuda').",
    )
    parser.add_argument(
        "--treatments",
        type=str,
        default=None,
        help="Optional comma-separated list of treatment names to execute.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional root directory for CSV/JSON summary outputs.",
    )
    parser.add_argument(
        "--tracking-dir",
        type=str,
        default=None,
        help="Optional local MLflow tracking directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.seed is not None:
        cfg["experiment"]["seeds"] = [int(args.seed)]
    elif args.seeds is not None:
        parsed_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if not parsed_seeds:
            raise ValueError("Empty --seeds argument.")
        cfg["experiment"]["seeds"] = parsed_seeds
    if args.resume:
        cfg["experiment"]["resume"] = True
    if args.device is not None:
        cfg["experiment"]["device"] = args.device
    if args.output_dir is not None:
        cfg["experiment"]["output_dir"] = args.output_dir
    if args.tracking_dir is not None:
        cfg["tracking"]["tracking_dir"] = args.tracking_dir
    if args.treatments is not None:
        selected = {name.strip() for name in args.treatments.split(",") if name.strip()}
        cfg["treatments"] = [t for t in cfg["treatments"] if t["name"] in selected]
        if not cfg["treatments"]:
            raise ValueError(f"No treatments matched filter: {sorted(selected)}")

    df = run_experiment_suite(cfg, config_path=Path(args.config))

    display_cols = [
        "seed",
        "treatment_name",
        "eval_device",
        "top1_accuracy",
        "macro_f1",
        "disk_size_mb",
        "nonzero_params",
        "gflops",
        "latency_ms_per_sample",
        "energy_per_1000_inferences_j",
        "inference_co2e_g",
        "is_pareto_optimal",
    ]
    available_cols = [c for c in display_cols if c in df.columns]
    print("\n=== TFM Green AI MLOps - Experiment Summary ===")
    if "eval_device" in df.columns and df["eval_device"].nunique() > 1:
        for dev, sub in df.groupby("eval_device"):
            print(f"\n--- Hardware Scenario: {dev} ---")
            print(sub[available_cols].to_string(index=False))
    else:
        print(df[available_cols].to_string(index=False))


if __name__ == "__main__":
    main()
