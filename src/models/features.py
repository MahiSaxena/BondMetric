"""Leak-free, permutation-invariant feature engineering for corporate bond valuation."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from src.config import RATING_TO_ORDINAL, SECTORS, SENIORITY_TO_ORDINAL
from src.data.schema import validate_instruments_df
from src.data.simulator import nss_yield
from src.models.base import MarketContext
from src.pricing.bond_math import batch_build_schedules, duration_and_convexity, yield_from_clean_price
from src.pricing.schedule import CashFlowSchedule, build_cashflow_schedule

SECTOR_TO_ID: dict[str, int] = {s: idx for idx, s in enumerate(SECTORS)}

FEATURE_COLUMNS: list[str] = [
    "rating_ordinal",
    "rating_missing",
    "tenor_years",
    "log_tenor",
    "approx_duration",
    "coupon_rate",
    "coupon_freq",
    "is_zero_coupon",
    "is_amortizing",
    "is_secured",
    "seniority_ord",
    "sector_id",
    "sector_unseen",
    "log_issue_size",
    "issue_size_missing",
    "days_since_last_trade_filled",
    "log_staleness",
    "missing_last_trade",
    "dampened_last_spread_bps",
    "last_trade_outlier_diff_bps",
    "comp_mean_spread_bps",
    "comp_std_spread_bps",
    "comp_min_dist",
    "bench_yield",
    "bench_level_5y",
    "curve_slope_10_2",
    "curve_curvature",
    "mkt_ig_spread_idx_bps",
    "mkt_hy_spread_idx_bps",
    "mkt_spread_disp_bps",
    "mkt_trade_activity",
]


def _lookup_curve_for_date(
    val_date: pd.Timestamp, context: MarketContext | None
) -> dict[str, float]:
    """Return latest benchmark curve parameters on or before val_date (no future leakage)."""
    if context is None or len(context.curve_df) == 0:
        return {
            "b0": 0.0735,
            "b1": -0.0085,
            "b2": 0.0040,
            "b3": 0.0030,
            "lam1": 1.8,
            "lam2": 6.5,
            "bench_2y": 0.069,
            "bench_5y": 0.071,
            "bench_10y": 0.073,
            "curve_slope_10_2": 0.004,
            "curve_curvature": 0.0,
        }

    c_dates = context.curve_df["date"].to_numpy()
    pos = int(np.searchsorted(c_dates, np.datetime64(val_date), side="right")) - 1
    pos = max(0, min(pos, len(context.curve_df) - 1))
    row = context.curve_df.iloc[pos]
    return {
        "b0": float(row["b0"]),
        "b1": float(row["b1"]),
        "b2": float(row["b2"]),
        "b3": float(row["b3"]),
        "lam1": float(row["lam1"]),
        "lam2": float(row["lam2"]),
        "bench_2y": float(row["bench_2y"]),
        "bench_5y": float(row["bench_5y"]),
        "bench_10y": float(row["bench_10y"]),
        "curve_slope_10_2": float(row["curve_slope_10_2"]),
        "curve_curvature": float(row["curve_curvature"]),
    }


def _compute_rating_ordinal(ratings: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    r_ord = np.empty(len(ratings), dtype=float)
    r_miss = np.zeros(len(ratings), dtype=float)
    for i, val in enumerate(ratings):
        s = str(val).strip().upper()
        if s in RATING_TO_ORDINAL:
            r_ord[i] = float(RATING_TO_ORDINAL[s])
        else:
            r_ord[i] = 5.0  # Conservative mid-investment-grade fallback ('A')
            r_miss[i] = 1.0
    return r_ord, r_miss


def _compute_sector_ids(sectors: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    s_id = np.empty(len(sectors), dtype=float)
    s_unseen = np.zeros(len(sectors), dtype=float)
    unseen_code = float(len(SECTORS))
    for i, val in enumerate(sectors):
        s = str(val).strip()
        if s in SECTOR_TO_ID:
            s_id[i] = float(SECTOR_TO_ID[s])
        else:
            s_id[i] = unseen_code
            s_unseen[i] = 1.0
    return s_id, s_unseen


def build_feature_matrix(
    raw_df: pd.DataFrame,
    context: MarketContext | None = None,
    k_comps: int = 5,
    include_explanations: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[CashFlowSchedule], list[str]]:
    """Build leak-free, row-order-invariant model features and cash-flow schedules.

    Returns:
        (normalized_df, X_features, schedules, comp_summaries)
    """
    df = validate_instruments_df(raw_df)
    n = len(df)
    if n == 0:
        empty_x = pd.DataFrame(columns=FEATURE_COLUMNS, dtype=float)
        return df, empty_x, [], []

    schedules = batch_build_schedules(df)

    val_dates = pd.to_datetime(df["valuation_date"])
    mat_dates = pd.to_datetime(df["maturity_date"])
    tenor_years = np.maximum((mat_dates - val_dates).dt.days.to_numpy(dtype=float) / 365.25, 0.0)

    r_ord, r_miss = _compute_rating_ordinal(df["rating"])
    s_id, s_unseen = _compute_sector_ids(df["sector"])
    sen_ord = np.array(
        [float(SENIORITY_TO_ORDINAL.get(str(s), 1)) for s in df["seniority"]], dtype=float
    )

    issue_size_raw = df["issue_size_cr"].to_numpy(dtype=float)
    issue_size_missing = np.isnan(issue_size_raw).astype(float)
    issue_size_filled = np.where(np.isnan(issue_size_raw), 250.0, np.maximum(issue_size_raw, 1.0))
    log_issue_size = np.log1p(issue_size_filled)

    # Pre-allocate date-dependent arrays
    bench_yield = df["benchmark_yield"].to_numpy(dtype=float).copy()
    bench_5y = np.empty(n, dtype=float)
    curve_slope = np.empty(n, dtype=float)
    curve_curv = np.empty(n, dtype=float)

    comp_mean = np.full(n, 150.0, dtype=float)
    comp_std = np.full(n, 35.0, dtype=float)
    comp_min_dist = np.full(n, 3.0, dtype=float)
    mkt_ig_idx = np.full(n, 95.0, dtype=float)
    mkt_hy_idx = np.full(n, 340.0, dtype=float)
    mkt_disp = np.full(n, 60.0, dtype=float)
    mkt_activity = np.full(n, 1.0, dtype=float)
    comp_summaries: list[str] = ["[]"] * n

    # Prepare trade tape arrays once for fast O(log T) date window slicing
    has_trades = context is not None and len(context.trades_df) > 0
    if has_trades:
        tdf = context.trades_df
        t_dates_ns = pd.DatetimeIndex(tdf["trade_date"]).asi8
        t_instr = tdf["instrument_id"].to_numpy()
        t_r_ord = np.array([float(RATING_TO_ORDINAL.get(str(r), 5.0)) for r in tdf["rating"]], dtype=float)
        t_s_id = np.array([float(SECTOR_TO_ID.get(str(s), -1.0)) for s in tdf["sector"]], dtype=float)
        t_tenor = tdf["tenor_years"].to_numpy(dtype=float)
        t_spread = tdf["trade_spread_bps"].to_numpy(dtype=float)
        t_is_ig = t_r_ord <= 6.0  # AAA..A-
        t_is_hy = t_r_ord >= 7.0  # BBB+..BB
        baseline_daily_trades = max(1.0, len(tdf) / max(1, tdf["trade_date"].nunique()))
    else:
        t_dates_ns = np.array([], dtype=np.int64)
        baseline_daily_trades = 1.0

    # Group by unique valuation_date so each date queries the curve and kNN tree once
    instr_ids = df["instrument_id"].to_numpy()
    date_groups = df.groupby("valuation_date", sort=False).indices

    for dt_val, idx_arr in date_groups.items():
        idx = np.asarray(idx_arr, dtype=int)
        ts = pd.Timestamp(dt_val)
        c_row = _lookup_curve_for_date(ts, context)

        bench_5y[idx] = c_row["bench_5y"]
        curve_slope[idx] = c_row["curve_slope_10_2"]
        curve_curv[idx] = c_row["curve_curvature"]

        need_bench = np.isnan(bench_yield[idx])
        if need_bench.any():
            taus = np.clip(tenor_years[idx[need_bench]], 0.05, 30.0)
            bench_yield[idx[need_bench]] = nss_yield(
                taus,
                c_row["b0"],
                c_row["b1"],
                c_row["b2"],
                c_row["b3"],
                c_row["lam1"],
                c_row["lam2"],
            )

        if not has_trades:
            continue

        # Strictly past trades: trade_date < valuation_date (zero lookahead!)
        ts_ns = ts.value
        hi = int(np.searchsorted(t_dates_ns, ts_ns, side="left"))
        lo_30 = int(np.searchsorted(t_dates_ns, (ts - pd.Timedelta(days=35)).value, side="left"))
        lo_15 = int(np.searchsorted(t_dates_ns, (ts - pd.Timedelta(days=20)).value, side="left"))

        if hi - lo_30 < 25:
            lo_30 = int(np.searchsorted(t_dates_ns, (ts - pd.Timedelta(days=120)).value, side="left"))
        if hi == 0 or hi <= lo_30:
            continue

        # Market regime indices strictly < t
        m_lo = lo_15 if (hi - lo_15 >= 10) else lo_30
        m_spreads = t_spread[m_lo:hi]
        m_ig = m_spreads[t_is_ig[m_lo:hi]]
        m_hy = m_spreads[t_is_hy[m_lo:hi]]
        ig_val = float(np.median(m_ig)) if len(m_ig) > 0 else float(np.median(m_spreads))
        hy_val = float(np.median(m_hy)) if len(m_hy) > 0 else ig_val + 200.0
        disp_val = float(np.percentile(m_spreads, 75) - np.percentile(m_spreads, 25)) if len(m_spreads) >= 4 else 50.0
        act_val = float((hi - lo_15) / max(1.0, 14.0 * baseline_daily_trades))

        mkt_ig_idx[idx] = ig_val
        mkt_hy_idx[idx] = hy_val
        mkt_disp[idx] = disp_val
        mkt_activity[idx] = np.clip(act_val, 0.05, 3.0)

        # Build cKDTree over recent trades in [lo_30, hi)
        pool_slice = slice(lo_30, hi)
        pool_r = t_r_ord[pool_slice]
        pool_t = np.log1p(np.maximum(t_tenor[pool_slice], 0.0))
        pool_s = t_s_id[pool_slice]
        pool_spr = t_spread[pool_slice]
        pool_ids = t_instr[pool_slice]

        # Keep up to the most recent 1,500 trade prints in pool for O(1) fast KDTree build
        if len(pool_spr) > 1500:
            pool_r = pool_r[-1500:]
            pool_t = pool_t[-1500:]
            pool_s = pool_s[-1500:]
            pool_spr = pool_spr[-1500:]
            pool_ids = pool_ids[-1500:]

        # Scaled feature space: rating dominates (weight 1.2), tenor (0.8), sector (0.25)
        pool_pts = np.column_stack([pool_r * 1.2, pool_t * 0.8, pool_s * 0.25])
        q_pts = np.column_stack(
            [
                r_ord[idx] * 1.2,
                np.log1p(np.maximum(tenor_years[idx], 0.0)) * 0.8,
                s_id[idx] * 0.25,
            ]
        )

        k_query = min(len(pool_pts), k_comps + 4)
        tree = cKDTree(pool_pts)
        dists, nbrs = tree.query(q_pts, k=k_query)
        if k_query == 1:
            dists = dists[:, None]
            nbrs = nbrs[:, None]

        # Vectorized aggregation excluding self-trades
        for local_j, row_idx in enumerate(idx):
            row_id = instr_ids[row_idx]
            n_idx = nbrs[local_j]
            n_dist = dists[local_j]
            mask_other = pool_ids[n_idx] != row_id
            valid_idx = n_idx[mask_other][:k_comps]
            valid_dist = n_dist[mask_other][:k_comps]
            if len(valid_idx) == 0:
                valid_idx = n_idx[:k_comps]
                valid_dist = n_dist[:k_comps]

            v_spr = pool_spr[valid_idx]
            weights = 1.0 / (valid_dist + 0.25)
            weights /= weights.sum()
            comp_mean[row_idx] = float(np.dot(weights, v_spr))
            comp_std[row_idx] = float(np.std(v_spr)) if len(v_spr) > 1 else 25.0
            comp_min_dist[row_idx] = float(valid_dist[0])

            if include_explanations:
                top_list = [
                    {
                        "instrument_id": str(pool_ids[int(ci)]),
                        "spread_bps": round(float(pool_spr[int(ci)]), 1),
                        "distance": round(float(cd), 3),
                    }
                    for ci, cd in zip(valid_idx[:3], valid_dist[:3])
                ]
                comp_summaries[row_idx] = json.dumps(top_list)

    # Approximate modified duration at benchmark + comp spread (strictly leak-free)
    approx_y = np.clip(bench_yield + comp_mean / 10000.0, 0.01, 0.50)
    approx_dur = np.empty(n, dtype=float)
    for i, sched in enumerate(schedules):
        md, _, _ = duration_and_convexity(sched, float(approx_y[i]))
        approx_dur[i] = md

    # Convert last_trade_price -> last_trade_yield when last_trade_yield is missing
    last_y = df["last_trade_yield"].to_numpy(dtype=float).copy()
    last_p = df["last_trade_price"].to_numpy(dtype=float)
    need_lty = np.isnan(last_y) & (~np.isnan(last_p))
    if need_lty.any():
        ltd_col = df["last_trade_date"]
        for row_idx in np.where(need_lty)[0]:
            ref_dt = ltd_col.iloc[row_idx] if pd.notna(ltd_col.iloc[row_idx]) else val_dates.iloc[row_idx]
            if pd.Timestamp(ref_dt) < mat_dates.iloc[row_idx]:
                lt_sched = build_cashflow_schedule(
                    valuation_date=ref_dt,
                    maturity_date=mat_dates.iloc[row_idx],
                    coupon_rate=float(df["coupon_rate"].iloc[row_idx]),
                    coupon_freq=int(df["coupon_freq"].iloc[row_idx]),
                    day_count=str(df["day_count"].iloc[row_idx]),
                    face_value=float(df["face_value"].iloc[row_idx]),
                    is_amortizing=bool(df["is_amortizing"].iloc[row_idx]),
                    amortization_rate=float(df["amortization_rate"].iloc[row_idx]),
                )
                try:
                    last_y[row_idx] = yield_from_clean_price(lt_sched, float(last_p[row_idx]))
                except ValueError:
                    last_y[row_idx] = np.nan

    # Compute last-trade spread & robust dampened blend toward comparables
    last_spread_raw = np.where(
        np.isnan(last_y), np.nan, (last_y - bench_yield) * 10000.0
    )
    days_raw = df["days_since_last_trade"].to_numpy(dtype=float)
    missing_lt = np.isnan(last_spread_raw) | np.isnan(days_raw)
    days_filled = np.where(missing_lt, 180.0, np.maximum(days_raw, 0.0))

    raw_diff = np.where(missing_lt, 0.0, np.abs(last_spread_raw - comp_mean))
    # Decay weight decreases with staleness and extreme outlier discrepancy
    staleness_w = np.where(missing_lt, 0.0, np.exp(-days_filled / 25.0))
    robust_w = staleness_w / (1.0 + (raw_diff / 120.0) ** 2)
    dampened_last_spread = np.where(
        missing_lt,
        comp_mean,
        robust_w * last_spread_raw + (1.0 - robust_w) * comp_mean,
    )

    x_dict: dict[str, Any] = {
        "rating_ordinal": r_ord,
        "rating_missing": r_miss,
        "tenor_years": tenor_years,
        "log_tenor": np.log1p(tenor_years),
        "approx_duration": approx_dur,
        "coupon_rate": df["coupon_rate"].to_numpy(dtype=float),
        "coupon_freq": df["coupon_freq"].to_numpy(dtype=float),
        "is_zero_coupon": (df["coupon_freq"].to_numpy(dtype=int) == 0).astype(float),
        "is_amortizing": df["is_amortizing"].to_numpy(dtype=bool).astype(float),
        "is_secured": df["is_secured"].to_numpy(dtype=bool).astype(float),
        "seniority_ord": sen_ord,
        "sector_id": s_id,
        "sector_unseen": s_unseen,
        "log_issue_size": log_issue_size,
        "issue_size_missing": issue_size_missing,
        "days_since_last_trade_filled": days_filled,
        "log_staleness": np.log1p(days_filled),
        "missing_last_trade": missing_lt.astype(float),
        "dampened_last_spread_bps": dampened_last_spread,
        "last_trade_outlier_diff_bps": raw_diff,
        "comp_mean_spread_bps": comp_mean,
        "comp_std_spread_bps": comp_std,
        "comp_min_dist": comp_min_dist,
        "bench_yield": bench_yield,
        "bench_level_5y": bench_5y,
        "curve_slope_10_2": curve_slope,
        "curve_curvature": curve_curv,
        "mkt_ig_spread_idx_bps": mkt_ig_idx,
        "mkt_hy_spread_idx_bps": mkt_hy_idx,
        "mkt_spread_disp_bps": mkt_disp,
        "mkt_trade_activity": mkt_activity,
    }
    x_df = pd.DataFrame(x_dict, columns=FEATURE_COLUMNS)
    # Persist computed benchmark_yield and missing flags on normalized df
    df["benchmark_yield"] = bench_yield
    df["days_since_last_trade"] = np.where(np.isnan(days_raw), np.nan, days_raw)
    df["missing_last_trade_flag"] = missing_lt

    return df, x_df, schedules, comp_summaries
