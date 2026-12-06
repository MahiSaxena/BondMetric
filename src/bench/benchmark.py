"""Reproducible benchmark suite, statistical validation, scaling tests, and HTML report driver."""

from __future__ import annotations

import json
import os
import platform
import time
import tracemalloc
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydantic
import scipy
import sklearn

from src.bench.metrics import bootstrap_ci_and_paired_test, evaluate_predictions
from src.config import CONFIDENCE_LEVELS, RESULTS_DIR, SEED, RuntimeBudget, set_global_seed
from src.data import build_splits, generate_sample_dataset, save_outputs
from src.models import (
    LastTradeBaseline,
    MarketContext,
    MatrixPricingBaseline,
    SpreadValuationModel,
)
from src.models.artifact import save_model_bundle
from src.models.features import build_feature_matrix
from src.ui.report import build_walkthrough_case, generate_html_report


def _environment_info(seed: int) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "seed": seed,
        "libraries": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lgb.__version__,
            "pydantic": pydantic.__version__,
        },
    }


def _save_benchmark_plots(metrics: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reliability diagram across splits
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    nom = [0.50, 0.80, 0.90, 0.95]
    ax.plot([0.45, 0.98], [0.45, 0.98], "k--", linewidth=1.2, label="Ideal")
    for sname, vals in metrics["reliability_diagram"].items():
        emp = [vals[f"cov_{int(n * 100)}"] for n in nom]
        ax.plot(nom, emp, marker="o", linewidth=2.0, label=sname)
    ax.set_title("Reliability Diagram (Nominal vs. Empirical Coverage)")
    ax.set_xlabel("Nominal Coverage")
    ax.set_ylabel("Empirical Coverage")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(out_dir / "calibration_plot.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 2. Coverage by segment bar chart
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    segs = list(metrics["segment_cov90"].keys())
    covs = [metrics["segment_cov90"][k] * 100.0 for k in segs]
    ax.bar(range(len(segs)), covs, color="#2563eb", alpha=0.88)
    ax.axhline(90.0, color="#dc2626", linestyle="--", label="90% Target")
    ax.set_xticks(range(len(segs)))
    ax.set_xticklabels(segs, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Coverage (%)")
    ax.set_ylim(0, 105)
    ax.set_title("90% Interval Coverage Across Generalization Segments")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(out_dir / "segment_coverage.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 3. Throughput scaling chart
    perf = metrics["performance"]["batch_scaling"]
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    sizes = [row["n_rows"] for row in perf]
    tps = [row["throughput_instr_per_sec"] for row in perf]
    ax.plot(sizes, tps, marker="s", linewidth=2.2, color="#0f766e")
    ax.set_xscale("log")
    ax.set_title("Inference Throughput vs. Batch Size (CPU)")
    ax.set_xlabel("Batch Size (instruments, log scale)")
    ax.set_ylabel("Throughput (instruments / sec)")
    ax.grid(True, which="both", alpha=0.25)
    fig.savefig(out_dir / "throughput_latency.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # 4. Regime shift ACI vs Static CQR comparison
    reg_static = metrics["splits"]["regime_shift_static"]["lgbm_spread_cqr"]
    reg_aci = metrics["splits"]["regime_shift_aci"]["lgbm_spread_cqr"]
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    lvls = ["50%", "80%", "90%", "95%"]
    x = np.arange(len(lvls))
    w = 0.35
    ax.bar(
        x - w / 2,
        [reg_static[f"cov_{k}"] * 100 for k in (50, 80, 90, 95)],
        width=w,
        label="Static Split CQR",
        color="#94a3b8",
    )
    ax.bar(
        x + w / 2,
        [reg_aci[f"cov_{k}"] * 100 for k in (50, 80, 90, 95)],
        width=w,
        label="Online ACI (gamma=0.05)",
        color="#2563eb",
    )
    for xi, nom_v in zip(x, [50, 80, 90, 95]):
        ax.plot([xi - 0.4, xi + 0.4], [nom_v, nom_v], "r--", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(lvls)
    ax.set_ylabel("Empirical Coverage (%)")
    ax.set_title("Regime Shift Coverage: Static CQR vs. Online ACI")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(out_dir / "regime_shift_aci.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def _measure_performance(
    model: SpreadValuationModel,
    pool_df: pd.DataFrame,
    ctx: MarketContext,
    seed: int,
) -> dict[str, Any]:
    """Measure single-row latency p50/p95/p99, batch scaling (1..100k), and bottleneck breakdown."""
    # Single-instrument latency across 40 queries
    latencies_ms: list[float] = []
    for i in range(min(40, len(pool_df))):
        row_df = pool_df.iloc[[i]]
        t0 = time.perf_counter()
        model.predict_interval(row_df, market_context=ctx, include_explanations=True)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.asarray(latencies_ms, dtype=float)
    latency_stats = {
        "n_queries": len(latencies_ms),
        "p50_ms": float(np.percentile(lat_arr, 50)),
        "p95_ms": float(np.percentile(lat_arr, 95)),
        "p99_ms": float(np.percentile(lat_arr, 99)),
    }

    # Batch throughput at 1, 1k, 10k, 100k
    rng = np.random.default_rng(seed)
    batch_scaling: list[dict[str, Any]] = []
    bottleneck_100k: dict[str, float] = {}

    for size in (1, 1_000, 10_000, 100_000):
        idx = rng.integers(0, len(pool_df), size=size)
        batch = pool_df.iloc[idx].reset_index(drop=True)

        if size == 100_000:
            # Profile exact stage breakdown at 10x/100k scale
            t0 = time.perf_counter()
            _, x_b, scheds, _ = build_feature_matrix(batch, context=ctx, include_explanations=False)
            t_feat = time.perf_counter() - t0

            t1 = time.perf_counter()
            model.predict_interval(batch, market_context=ctx, include_explanations=False)
            t_total = time.perf_counter() - t1

            bottleneck_100k = {
                "feature_and_schedule_sec": round(t_feat, 3),
                "total_predict_interval_sec": round(t_total, 3),
                "model_cqr_pricing_sec": round(max(0.0, t_total - t_feat), 3),
                "n_unique_schedules": len({id(s) for s in scheds}),
            }
            dt = t_total
        else:
            t0 = time.perf_counter()
            model.predict_interval(batch, market_context=ctx, include_explanations=False)
            dt = time.perf_counter() - t0

        batch_scaling.append(
            {
                "n_rows": size,
                "elapsed_sec": round(dt, 4),
                "throughput_instr_per_sec": round(size / max(dt, 1e-6), 1),
            }
        )

    return {
        "single_instrument_latency": latency_stats,
        "batch_scaling": batch_scaling,
        "scale_100k_breakdown": bottleneck_100k,
    }


def _run_inline_invariant_checks(
    splits: Any,
    preds_by_split: dict[str, pd.DataFrame],
) -> dict[str, bool]:
    """Run core invariant assertions at the end of `make run` pipeline."""
    checks: dict[str, bool] = {}
    for name in ("temporal", "unseen_issuer", "extreme_illiquidity"):
        p = preds_by_split[name]
        num = p.select_dtypes(include=[np.number]).to_numpy()
        nested = (
            (p["price_lower_95"] <= p["price_lower_90"] + 1e-9).all()
            and (p["price_lower_90"] <= p["price_lower_80"] + 1e-9).all()
            and (p["price_lower_80"] <= p["price_lower_50"] + 1e-9).all()
            and (p["price_lower_50"] <= p["pred_clean_price"] + 1e-8).all()
            and (p["pred_clean_price"] <= p["price_upper_50"] + 1e-8).all()
            and (p["price_upper_50"] <= p["price_upper_80"] + 1e-9).all()
            and (p["price_upper_80"] <= p["price_upper_90"] + 1e-9).all()
            and (p["price_upper_90"] <= p["price_upper_95"] + 1e-9).all()
        )
        checks[f"{name}_finite_positive_nested"] = bool(
            np.isfinite(num).all() and (p["pred_clean_price"] > 0).all() and nested
        )
    return checks


def run_full_pipeline(
    seed: int = SEED,
    results_dir: str | Path = RESULTS_DIR,
) -> int:
    """Execute end-to-end pipeline: simulate -> train -> calibrate -> evaluate -> bench -> report."""
    set_global_seed(seed)
    budget = RuntimeBudget()
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tracemalloc.start()

    # 1. Generate sample market & splits
    ds = generate_sample_dataset(seed=seed, n_days=460, n_issuers=180, obs_stride_days=5)
    splits = build_splits(ds.observations_df, seed=seed)
    ctx = MarketContext(curve_df=ds.curve_df, trades_df=ds.trades_df)
    budget.check("data_generation")

    # 2. Train & calibrate baselines and main model
    t_train0 = time.perf_counter()
    base_a = LastTradeBaseline(seed=seed).fit(splits.train_df, market_context=ctx)
    base_b = MatrixPricingBaseline(seed=seed).fit(splits.train_df, market_context=ctx)
    main = SpreadValuationModel(seed=seed, n_estimators=180, aci_gamma=0.05).fit(
        splits.train_df, cal_df=splits.cal_df, market_context=ctx
    )
    train_time_sec = time.perf_counter() - t_train0
    save_model_bundle(main, ctx, out_dir / "model_bundle.joblib")
    budget.check("model_training")

    # 3. Evaluate across all splits + ACI regime-shift comparison
    eval_splits = {
        "temporal": (splits.temporal_df, False),
        "unseen_issuer": (splits.unseen_issuer_df, False),
        "extreme_illiquidity": (splits.extreme_illiquidity_df, False),
        "regime_shift_static": (splits.regime_shift_df, False),
        "regime_shift_aci": (splits.regime_shift_df, True),
    }

    split_metrics: dict[str, Any] = {}
    main_preds: dict[str, pd.DataFrame] = {}
    stat_tests: dict[str, Any] = {}

    for sname, (df_sp, use_aci) in eval_splits.items():
        pm = main.predict_interval(
            df_sp, levels=CONFIDENCE_LEVELS, market_context=ctx, online_aci=use_aci, include_explanations=False
        )
        pa = base_a.predict_interval(df_sp, levels=CONFIDENCE_LEVELS, market_context=ctx, include_explanations=False)
        pb = base_b.predict_interval(df_sp, levels=CONFIDENCE_LEVELS, market_context=ctx, include_explanations=False)
        main_preds[sname] = pm
        split_metrics[sname] = {
            main.name: evaluate_predictions(df_sp, pm),
            base_a.name: evaluate_predictions(df_sp, pa),
            base_b.name: evaluate_predictions(df_sp, pb),
        }
        y_true = df_sp["true_yield"].to_numpy(dtype=float)
        stat_tests[sname] = {
            "vs_baseline_a": bootstrap_ci_and_paired_test(
                y_true, pm["pred_yield"].to_numpy(), pa["pred_yield"].to_numpy(), seed=seed
            ),
            "vs_baseline_b": bootstrap_ci_and_paired_test(
                y_true, pm["pred_yield"].to_numpy(), pb["pred_yield"].to_numpy(), seed=seed
            ),
        }

    # Save sample evaluation predictions
    eval_out = main.predict_interval(
        splits.unseen_issuer_df.iloc[:150],
        levels=CONFIDENCE_LEVELS,
        market_context=ctx,
        include_explanations=True,
    )
    save_outputs(eval_out, out_dir / "eval_predictions.csv")
    budget.check("split_evaluation")

    # 4. Per-liquidity-bucket breakdown on held-out temporal + unseen calm pool
    held_calm = pd.concat([splits.temporal_df, splits.unseen_issuer_df], ignore_index=True)
    held_pred = pd.concat(
        [main_preds["temporal"], main_preds["unseen_issuer"]], ignore_index=True
    )
    liq_metrics: dict[str, Any] = {}
    for tier in ("liquid", "semi_liquid", "illiquid"):
        mask = held_calm["liquidity_tier"].to_numpy() == tier
        if mask.any():
            liq_metrics[tier] = evaluate_predictions(
                held_calm.iloc[mask].reset_index(drop=True),
                held_pred.iloc[mask].reset_index(drop=True),
            )

    # 5. Performance & 10x scale profiling (100k rows)
    perf_metrics = _measure_performance(main, held_calm, ctx, seed=seed)
    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    perf_metrics["train_time_sec"] = round(train_time_sec, 3)
    perf_metrics["peak_memory_mb"] = round(peak_mem_bytes / (1024.0 * 1024.0), 2)
    budget.check("performance_benchmark")

    # 6. Inline invariants & walkthrough + report
    invariant_checks = _run_inline_invariant_checks(splits, main_preds)
    assert all(invariant_checks.values()), f"Invariant check failed: {invariant_checks}"

    walkthrough = build_walkthrough_case(main, ctx)
    reliability_diagram = {
        k: {f"cov_{p}": split_metrics[k][main.name][f"cov_{p}"] for p in (50, 80, 90, 95)}
        for k in ("temporal", "unseen_issuer", "extreme_illiquidity", "regime_shift_aci")
    }
    segment_cov90 = {
        "Temporal": split_metrics["temporal"][main.name]["cov_90"],
        "Unseen Issuer": split_metrics["unseen_issuer"][main.name]["cov_90"],
        "Extreme Illiquidity": split_metrics["extreme_illiquidity"][main.name]["cov_90"],
        "Regime (Static)": split_metrics["regime_shift_static"][main.name]["cov_90"],
        "Regime (ACI)": split_metrics["regime_shift_aci"][main.name]["cov_90"],
    }
    for tier, tm in liq_metrics.items():
        segment_cov90[f"Tier:{tier}"] = tm["cov_90"]

    total_elapsed = budget.check("complete")
    metrics_payload: dict[str, Any] = {
        "environment": _environment_info(seed),
        "data_assumptions": {
            "n_days": ds.config.n_days,
            "n_issuers": ds.config.n_issuers,
            "n_bonds": len(ds.bonds_df),
            "n_trades": len(ds.trades_df),
            "n_observations": len(ds.observations_df),
            "train_rows": len(splits.train_df),
            "cal_rows": len(splits.cal_df),
            "stress_start_frac": ds.config.stress_start_frac,
        },
        "total_pipeline_elapsed_sec": round(total_elapsed, 3),
        "runtime_budget_sec": budget.max_seconds,
        "splits": split_metrics,
        "liquidity_buckets": liq_metrics,
        "statistical_tests": stat_tests,
        "performance": perf_metrics,
        "reliability_diagram": reliability_diagram,
        "segment_cov90": segment_cov90,
        "invariant_checks": invariant_checks,
        "walkthrough": walkthrough,
    }

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    _save_benchmark_plots(metrics_payload, out_dir)
    generate_html_report(walkthrough, metrics_payload, output_path=out_dir / "report.html")

    # Print formatted summary table
    print("\n=== BondMetric Benchmark Summary ===")
    print(f"Elapsed: {total_elapsed:.2f}s / {budget.max_seconds:.0f}s | Peak Memory: {perf_metrics['peak_memory_mb']:.1f} MB | Train Time: {train_time_sec:.2f}s")
    header = f"{'Split':22s} | {'Main MAE':>8s} | {'BaseA':>7s} | {'BaseB':>7s} | {'PriceMAE':>8s} | {'Cov90':>6s} | {'Wink90':>7s} | {'ECE':>6s}"
    print(header)
    print("-" * len(header))
    for sname in eval_splits:
        mm = split_metrics[sname][main.name]
        ma = split_metrics[sname][base_a.name]
        mb = split_metrics[sname][base_b.name]
        print(
            f"{sname:22s} | {mm['yield_mae_bps']:7.1f}b | {ma['yield_mae_bps']:6.1f}b | {mb['yield_mae_bps']:6.1f}b | "
            f"{mm['price_mae']:8.3f} | {mm['cov_90']*100:5.1f}% | {mm['winkler_90_bps']:7.1f} | {mm['ece']:6.3f}"
        )
    print("\nBatch Throughput:")
    for row in perf_metrics["batch_scaling"]:
        print(f"  n={row['n_rows']:6d}: {row['elapsed_sec']:.4f}s ({row['throughput_instr_per_sec']:,.1f} instr/sec)")
    print(f"Artifacts written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_full_pipeline())
