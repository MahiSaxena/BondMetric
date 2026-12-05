"""Calibration, accuracy, and statistical validation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, ttest_rel

from src.config import CONFIDENCE_LEVELS, SEED


def wilson_lower_bound(k: int, n: int, confidence: float = 0.95) -> float:
    """Compute the one-sided Wilson score confidence lower bound for binomial coverage."""
    if n <= 0:
        return 0.0
    p_hat = k / n
    z = float(norm.ppf(confidence))
    denom = 1.0 + (z * z) / n
    center = p_hat + (z * z) / (2.0 * n)
    margin = z * np.sqrt((p_hat * (1.0 - p_hat) + (z * z) / (4.0 * n)) / n)
    return float((center - margin) / denom)


def winkler_interval_score(
    y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float
) -> np.ndarray:
    """Compute per-sample Winkler / interval score (lower is better)."""
    width = upper - lower
    below = np.maximum(0.0, lower - y_true)
    above = np.maximum(0.0, y_true - upper)
    return width + (2.0 / alpha) * (below + above)


def pinball_loss(y_true: np.ndarray, q_pred: np.ndarray, alpha: float) -> float:
    """Compute mean pinball (quantile) loss for quantile level alpha."""
    diff = y_true - q_pred
    loss = np.where(diff >= 0.0, alpha * diff, (alpha - 1.0) * diff)
    return float(np.mean(loss))


def compute_calibration_ece(coverage_by_level: dict[float, float]) -> float:
    """Compute mean absolute calibration error (ECE-style reliability error) across levels."""
    errs = [abs(emp - nom) for nom, emp in coverage_by_level.items()]
    return float(np.mean(errs)) if errs else 0.0


def evaluate_predictions(
    df_true: pd.DataFrame,
    pred_df: pd.DataFrame,
    levels: tuple[float, ...] = CONFIDENCE_LEVELS,
) -> dict[str, Any]:
    """Compute accuracy (price & yield), coverage, Winkler, pinball, and ECE metrics."""
    y_true_yld = df_true["true_yield"].to_numpy(dtype=float)
    y_true_spr = df_true["true_spread_bps"].to_numpy(dtype=float)
    y_pred_yld = pred_df["pred_yield"].to_numpy(dtype=float)
    y_pred_spr = pred_df["pred_spread_bps"].to_numpy(dtype=float)

    # Compute ground-truth clean price if present, else price via true_yield & schedules
    if "true_clean_price" in df_true.columns:
        p_true = df_true["true_clean_price"].to_numpy(dtype=float)
    else:
        from src.pricing.bond_math import batch_build_schedules, batch_price_from_yields

        scheds = batch_build_schedules(df_true)
        p_true, _, _ = batch_price_from_yields(scheds, y_true_yld)

    p_pred = pred_df["pred_clean_price"].to_numpy(dtype=float)
    yld_err_bps = (y_pred_yld - y_true_yld) * 10000.0
    spr_err_bps = y_pred_spr - y_true_spr
    p_err = p_pred - p_true

    metrics: dict[str, Any] = {
        "n": int(len(df_true)),
        "yield_mae_bps": float(np.mean(np.abs(yld_err_bps))),
        "yield_rmse_bps": float(np.sqrt(np.mean(yld_err_bps ** 2))),
        "spread_mae_bps": float(np.mean(np.abs(spr_err_bps))),
        "price_mae": float(np.mean(np.abs(p_err))),
        "price_rmse": float(np.sqrt(np.mean(p_err ** 2))),
        "mean_confidence": float(np.mean(pred_df["confidence_score"])),
    }

    cov_map: dict[float, float] = {}
    pinball_vals: list[float] = []
    for lvl in levels:
        pct = int(round(lvl * 100))
        alpha = 1.0 - lvl
        lo_y = pred_df[f"yield_lower_{pct}"].to_numpy(dtype=float)
        hi_y = pred_df[f"yield_upper_{pct}"].to_numpy(dtype=float)
        lo_spr = (lo_y - pred_df["benchmark_yield"].to_numpy(dtype=float)) * 10000.0
        hi_spr = (hi_y - pred_df["benchmark_yield"].to_numpy(dtype=float)) * 10000.0

        covered = (y_true_yld >= lo_y) & (y_true_yld <= hi_y)
        k_cov = int(np.sum(covered))
        cov = float(k_cov / max(1, len(covered)))
        cov_map[lvl] = cov
        metrics[f"cov_{pct}"] = cov
        metrics[f"wilson_lb_{pct}"] = wilson_lower_bound(k_cov, len(covered), confidence=0.95)
        metrics[f"binom_pval_{pct}"] = float(
            binomtest(k_cov, max(1, len(covered)), p=lvl, alternative="less").pvalue
        )
        metrics[f"width_{pct}_bps"] = float(np.mean(hi_spr - lo_spr))
        metrics[f"price_width_{pct}"] = float(
            np.mean(pred_df[f"price_upper_{pct}"] - pred_df[f"price_lower_{pct}"])
        )
        metrics[f"winkler_{pct}_bps"] = float(
            np.mean(winkler_interval_score(y_true_spr, lo_spr, hi_spr, alpha=alpha))
        )
        pinball_vals.append(pinball_loss(y_true_spr, lo_spr, alpha / 2.0))
        pinball_vals.append(pinball_loss(y_true_spr, hi_spr, 1.0 - alpha / 2.0))

    metrics["pinball_loss_bps"] = float(np.mean(pinball_vals))
    metrics["ece"] = compute_calibration_ece(cov_map)
    return metrics


def bootstrap_ci_and_paired_test(
    y_true_yield: np.ndarray,
    pred_main_yield: np.ndarray,
    pred_base_yield: np.ndarray,
    n_boot: int = 300,
    seed: int = SEED,
) -> dict[str, float]:
    """Compute bootstrap 95% CI on yield MAE (bps) and paired t-test vs baseline."""
    rng = np.random.default_rng(seed)
    err_m = np.abs(pred_main_yield - y_true_yield) * 10000.0
    err_b = np.abs(pred_base_yield - y_true_yield) * 10000.0
    n = len(err_m)
    boot_mae = np.empty(n_boot, dtype=float)
    boot_diff = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_mae[b] = float(np.mean(err_m[idx]))
        boot_diff[b] = float(np.mean(err_b[idx] - err_m[idx]))

    stat = ttest_rel(err_b, err_m, alternative="greater")
    return {
        "main_mae_bps": float(np.mean(err_m)),
        "main_mae_ci95_lo": float(np.percentile(boot_mae, 2.5)),
        "main_mae_ci95_hi": float(np.percentile(boot_mae, 97.5)),
        "mae_gain_vs_base_bps": float(np.mean(err_b - err_m)),
        "gain_ci95_lo": float(np.percentile(boot_diff, 2.5)),
        "gain_ci95_hi": float(np.percentile(boot_diff, 97.5)),
        "paired_t_stat": float(stat.statistic),
        "paired_p_value": float(stat.pvalue),
    }
