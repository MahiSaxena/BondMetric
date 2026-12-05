"""Command-line interface for pricing arbitrary CSV/Parquet files and running end-to-end pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import CONFIDENCE_LEVELS, RESULTS_DIR, SEED, RuntimeBudget, configure_logging, set_global_seed
from src.data import load_instruments, save_outputs
from src.models.artifact import DEFAULT_BUNDLE_PATH, load_or_train_bundle
from src.ui.report import build_walkthrough_case


def _cmd_price(args: argparse.Namespace) -> int:
    logger = configure_logging()
    set_global_seed(args.seed)
    budget = RuntimeBudget()

    df = load_instruments(args.input)
    model, ctx = load_or_train_bundle(path=args.model_path, seed=args.seed)
    preds = model.predict_interval(
        df,
        levels=CONFIDENCE_LEVELS,
        market_context=ctx,
        include_explanations=not args.no_explanations,
    )
    out_path = save_outputs(preds, args.output)
    elapsed = budget.check("cli_price")
    logger.info("Priced %d instruments -> %s in %.2fs", len(preds), out_path, elapsed)
    return 0


def _cmd_walkthrough(args: argparse.Namespace) -> int:
    set_global_seed(args.seed)
    model, ctx = load_or_train_bundle(path=args.model_path, seed=args.seed)
    wt = build_walkthrough_case(model, ctx)
    print(json.dumps(wt, indent=2))
    return 0


def _cmd_run_all(args: argparse.Namespace) -> int:
    from src.bench.benchmark import run_full_pipeline

    return run_full_pipeline(seed=args.seed, results_dir=Path(args.results_dir))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="src.cli",
        description="BondMetric CLI — Illiquid Fixed-Income Valuation & Uncertainty Calibration",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_price = sub.add_parser("price", help="Price an arbitrary CSV/Parquet batch of instruments.")
    p_price.add_argument("--input", required=True, help="Input CSV or Parquet path.")
    p_price.add_argument("--output", required=True, help="Output CSV, Parquet, or JSON path.")
    p_price.add_argument(
        "--model-path",
        default=str(DEFAULT_BUNDLE_PATH),
        help="Path to cached trained model bundle.",
    )
    p_price.add_argument("--seed", type=int, default=SEED, help="Deterministic random seed.")
    p_price.add_argument(
        "--no-explanations",
        action="store_true",
        help="Skip per-row SHAP/comparable JSON formatting for maximum throughput.",
    )
    p_price.set_defaults(func=_cmd_price)

    p_wt = sub.add_parser("walkthrough", help="Run the unlisted BBB+ 4Y NCD 60-day stale walkthrough.")
    p_wt.add_argument("--model-path", default=str(DEFAULT_BUNDLE_PATH))
    p_wt.add_argument("--seed", type=int, default=SEED)
    p_wt.set_defaults(func=_cmd_walkthrough)

    p_all = sub.add_parser(
        "run-all",
        help="Run end-to-end sample data generation, training, calibration, evaluation, benchmarks, and HTML report.",
    )
    p_all.add_argument("--seed", type=int, default=SEED)
    p_all.add_argument("--results-dir", default=str(RESULTS_DIR))
    p_all.set_defaults(func=_cmd_run_all)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
