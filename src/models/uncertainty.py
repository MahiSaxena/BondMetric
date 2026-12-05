"""Locally adaptive CQR, Adaptive Conformal Inference (ACI), OOD scoring, and interval assembly."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import CONFIDENCE_LEVELS, QUANTILE_ALPHAS
from src.pricing.bond_math import batch_exact_price_quantiles, batch_price_from_yields
from src.pricing.schedule import CashFlowSchedule

OOD_NUMERIC_COLS: tuple[str, ...] = (
    "tenor_years",
    "coupon_rate",
    "log_issue_size",
    "comp_mean_spread_bps",
    "bench_yield",
    "mkt_spread_disp_bps",
)


@dataclass
class ConformalCalibrator:
    """Locally adaptive split-CQR calibrator with OOD detection and online ACI."""

    levels: tuple[float, ...] = CONFIDENCE_LEVELS
    aci_gamma: float = 0.05
    recent_window_frac: float = 1.0

    # Fitted distribution statistics for OOD and regime stress detection
    ood_means: np.ndarray = field(default_factory=lambda: np.zeros(len(OOD_NUMERIC_COLS)))
    ood_stds: np.ndarray = field(default_factory=lambda: np.ones(len(OOD_NUMERIC_COLS)))
    ood_dist_ref: float = 3.0
    base_mkt_disp: float = 60.0
    std_mkt_disp: float = 20.0
    base_mkt_hy: float = 340.0
    std_mkt_hy: float = 60.0
    seen_issuers: set[str] = field(default_factory=set)
    unseen_issuer_scale: float = 1.25
    unseen_issuer_add_bps: float = 14.0

    # Calibration conformity score pools per level -> sorted array for fast online alpha_t lookup
    score_pools: dict[float, np.ndarray] = field(default_factory=dict)
    cal_q_hat: dict[float, float] = field(default_factory=dict)

    def fit_ood_reference(
        self, x_train: pd.DataFrame, issuer_ids: pd.Series | None = None
    ) -> None:
        """Record training feature mean/std, seen issuers, and baseline market regime statistics."""
        mat = x_train[list(OOD_NUMERIC_COLS)].to_numpy(dtype=float)
        self.ood_means = np.nanmean(mat, axis=0)
        self.ood_stds = np.maximum(np.nanstd(mat, axis=0), 1e-4)

        dists = self._raw_feature_distance(x_train)
        self.ood_dist_ref = float(max(1.5, np.percentile(dists, 90)))

        self.base_mkt_disp = float(np.nanmedian(x_train["mkt_spread_disp_bps"]))
        self.std_mkt_disp = float(max(10.0, np.nanstd(x_train["mkt_spread_disp_bps"])))
        self.base_mkt_hy = float(np.nanmedian(x_train["mkt_hy_spread_idx_bps"]))
        self.std_mkt_hy = float(max(20.0, np.nanstd(x_train["mkt_hy_spread_idx_bps"])))

        if issuer_ids is not None:
            self.seen_issuers = {str(x) for x in issuer_ids.unique()} - {"UNKNOWN_ISSUER"}

    def _raw_feature_distance(self, x_df: pd.DataFrame) -> np.ndarray:
        mat = x_df[list(OOD_NUMERIC_COLS)].to_numpy(dtype=float)
        z = (mat - self.ood_means[None, :]) / self.ood_stds[None, :]
        z = np.nan_to_num(z, nan=2.0, posinf=6.0, neginf=-6.0)
        return np.sqrt(np.mean(z * z, axis=1))

    def compute_ood_and_multipliers(
        self, x_df: pd.DataFrame, issuer_ids: pd.Series | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute (ood_score, m_staleness, m_regime, m_ood) arrays in [0,1] / [1, inf)."""
        feat_dist = self._raw_feature_distance(x_df)
        comp_dist = np.maximum(x_df["comp_min_dist"].to_numpy(dtype=float), 0.0)
        r_miss = x_df["rating_missing"].to_numpy(dtype=float)
        s_unseen = x_df["sector_unseen"].to_numpy(dtype=float)
        m_lt = x_df["missing_last_trade"].to_numpy(dtype=float)
        outlier_diff = np.maximum(x_df["last_trade_outlier_diff_bps"].to_numpy(dtype=float), 0.0)
        if issuer_ids is not None and len(self.seen_issuers) > 0:
            iss_unseen = np.array(
                [0.0 if str(iss) in self.seen_issuers else 1.0 for iss in issuer_ids],
                dtype=float,
            )
        else:
            iss_unseen = np.zeros(len(x_df), dtype=float)

        # Normalized OOD score in [0, 1]
        raw_ood = (
            0.50 * np.maximum(0.0, feat_dist / max(1.0, self.ood_dist_ref) - 0.55)
            + 0.25 * np.maximum(0.0, comp_dist / 2.5 - 0.20)
            + 0.30 * r_miss
            + 0.25 * s_unseen
            + 0.14 * iss_unseen
            + 0.15 * np.minimum(outlier_diff / 150.0, 1.5)
        )
        ood_score = np.clip(1.0 - np.exp(-raw_ood), 0.0, 1.0)

        # Staleness multiplier (>= 1.0, strictly non-decreasing in days_since_last_trade & missing_lt)
        days = np.maximum(x_df["days_since_last_trade_filled"].to_numpy(dtype=float), 0.0)
        m_stale = (
            1.0
            + 0.14 * np.log1p(days / 5.0)
            + 0.20 * m_lt
            + 0.08 * np.minimum(outlier_diff / 100.0, 3.0)
        )

        # Regime stress multiplier (>= 1.0, widens when market spread dispersion or HY index spikes)
        disp = x_df["mkt_spread_disp_bps"].to_numpy(dtype=float)
        hy = x_df["mkt_hy_spread_idx_bps"].to_numpy(dtype=float)
        disp_z = np.maximum(0.0, (disp - self.base_mkt_disp) / self.std_mkt_disp)
        hy_z = np.maximum(0.0, (hy - self.base_mkt_hy) / self.std_mkt_hy)
        m_regime = 1.0 + 0.20 * np.minimum(disp_z + 0.6 * hy_z, 5.0)

        # OOD multiplier (>= 1.0); unseen issuers receive the learned epistemic scale
        m_ood = (
            1.0
            + 0.55 * ood_score
            + 0.20 * r_miss
            + 0.15 * s_unseen
            + (self.unseen_issuer_scale - 1.0) * iss_unseen
        )

        return ood_score, m_stale, m_regime, m_ood

    def fit_calibration(
        self,
        y_true_spread: np.ndarray,
        point_spread: np.ndarray,
        half_lo_by_level: dict[float, np.ndarray],
        half_hi_by_level: dict[float, np.ndarray],
        x_cal: pd.DataFrame,
        cal_dates: pd.Series | None = None,
        issuer_ids: pd.Series | None = None,
        extra_scores_by_level: dict[float, np.ndarray] | None = None,
    ) -> None:
        """Calibrate normalized CQR score quantiles on recent cal_df + optional out-of-issuer scores."""
        _, m_stale, m_regime, m_ood = self.compute_ood_and_multipliers(x_cal, issuer_ids=issuer_ids)
        m_total = m_stale * m_regime * m_ood

        # Recent time-aware slice: keep the most recent fraction of calibration dates
        mask = np.ones(len(y_true_spread), dtype=bool)
        if cal_dates is not None and len(cal_dates) > 200:
            dt = pd.to_datetime(cal_dates)
            cutoff = dt.quantile(1.0 - self.recent_window_frac)
            recent_mask = (dt >= cutoff).to_numpy()
            if recent_mask.sum() >= 150:
                mask = recent_mask

        # Use 90% base half-width as the heteroskedastic normalization scale sigma_base
        ref_lvl = 0.90 if 0.90 in half_lo_by_level else self.levels[-1]
        sigma_base = np.maximum(
            5.0, 0.5 * (half_lo_by_level[ref_lvl] + half_hi_by_level[ref_lvl])
        )

        self.score_pools.clear()
        self.cal_q_hat.clear()

        for lvl in self.levels:
            alpha = 1.0 - lvl
            h_lo = np.maximum(2.0, half_lo_by_level[lvl])
            h_hi = np.maximum(2.0, half_hi_by_level[lvl])
            q_lo_adj = point_spread - m_total * h_lo
            q_hi_adj = point_spread + m_total * h_hi

            denom = m_total * sigma_base
            scores = np.maximum(q_lo_adj - y_true_spread, y_true_spread - q_hi_adj) / denom
            scores_recent = scores[mask]
            if extra_scores_by_level is not None and lvl in extra_scores_by_level:
                scores_combined = np.concatenate([scores_recent, extra_scores_by_level[lvl]])
            else:
                scores_combined = scores_recent
            scores_sorted = np.sort(scores_combined)

            n_cal = len(scores_sorted)
            # Panel-effective sample size accounts for cross-sectional & temporal autocorrelation
            n_eff = max(20.0, n_cal / 18.0)
            q_level = min(1.0, ((1.0 - alpha) * (n_eff + 1.0)) / n_eff)
            q_hat = float(np.quantile(scores_sorted, q_level, method="higher"))

            self.score_pools[lvl] = scores_sorted
            self.cal_q_hat[lvl] = q_hat

    def _lookup_score_quantile(self, lvl: float, target_coverage: float) -> float:
        pool = self.score_pools.get(lvl)
        if pool is None or len(pool) == 0:
            return 0.0
        n_cal = len(pool)
        q_prob = float(np.clip((target_coverage * (n_cal + 1.0)) / n_cal, 0.0, 1.0))
        return float(np.quantile(pool, q_prob, method="higher"))

    def apply(
        self,
        point_spread: np.ndarray,
        half_lo_by_level: dict[float, np.ndarray],
        half_hi_by_level: dict[float, np.ndarray],
        x_df: pd.DataFrame,
        val_dates: pd.Series | None = None,
        y_true_spread: np.ndarray | None = None,
        online_aci: bool = False,
        issuer_ids: pd.Series | None = None,
    ) -> tuple[dict[float, np.ndarray], dict[float, np.ndarray], np.ndarray, np.ndarray]:
        """Apply locally adaptive CQR (and optional online ACI) to produce calibrated spread bounds."""
        n = len(point_spread)
        ood_score, m_stale, m_regime, m_ood = self.compute_ood_and_multipliers(
            x_df, issuer_ids=issuer_ids
        )
        m_total = m_stale * m_regime * m_ood

        ref_lvl = 0.90 if 0.90 in half_lo_by_level else self.levels[-1]
        sigma_base = np.maximum(
            5.0, 0.5 * (half_lo_by_level[ref_lvl] + half_hi_by_level[ref_lvl])
        )

        lowers: dict[float, np.ndarray] = {lvl: np.empty(n, dtype=float) for lvl in self.levels}
        uppers: dict[float, np.ndarray] = {lvl: np.empty(n, dtype=float) for lvl in self.levels}

        if issuer_ids is not None and len(self.seen_issuers) > 0:
            iss_unseen_mask = np.array(
                [0.0 if str(iss) in self.seen_issuers else 1.0 for iss in issuer_ids],
                dtype=float,
            )
        else:
            iss_unseen_mask = np.zeros(n, dtype=float)
        # Additive epistemic issuer uncertainty scaled via Gaussian quantile ratio z_lvl / z_90
        from scipy.stats import norm

        z_90 = float(norm.ppf(0.95))
        add_by_lvl = {
            lvl: iss_unseen_mask * self.unseen_issuer_add_bps * (float(norm.ppf(0.5 + 0.5 * lvl)) / z_90)
            for lvl in self.levels
        }

        if not online_aci or val_dates is None or y_true_spread is None or len(self.score_pools) == 0:
            for lvl in self.levels:
                q_hat = self.cal_q_hat.get(lvl, 0.0)
                eff_lo = m_total * np.maximum(2.0, half_lo_by_level[lvl] + q_hat * sigma_base) + add_by_lvl[lvl]
                eff_hi = m_total * np.maximum(2.0, half_hi_by_level[lvl] + q_hat * sigma_base) + add_by_lvl[lvl]
                lowers[lvl] = point_spread - eff_lo
                uppers[lvl] = point_spread + eff_hi
        else:
            # Strict chronological online ACI update across dates (zero lookahead within date t)
            dates_arr = pd.to_datetime(val_dates).to_numpy()
            unique_dates = np.sort(np.unique(dates_arr))
            alpha_t = {lvl: 1.0 - lvl for lvl in self.levels}

            for dt in unique_dates:
                mask_dt = dates_arr == dt
                for lvl in self.levels:
                    target_cov = 1.0 - alpha_t[lvl]
                    q_hat = self._lookup_score_quantile(lvl, target_cov)
                    eff_lo = (
                        m_total[mask_dt]
                        * np.maximum(2.0, half_lo_by_level[lvl][mask_dt] + q_hat * sigma_base[mask_dt])
                        + add_by_lvl[lvl][mask_dt]
                    )
                    eff_hi = (
                        m_total[mask_dt]
                        * np.maximum(2.0, half_hi_by_level[lvl][mask_dt] + q_hat * sigma_base[mask_dt])
                        + add_by_lvl[lvl][mask_dt]
                    )
                    lo_dt = point_spread[mask_dt] - eff_lo
                    hi_dt = point_spread[mask_dt] + eff_hi
                    lowers[lvl][mask_dt] = lo_dt
                    uppers[lvl][mask_dt] = hi_dt

                    # Observe realized miscoverage AFTER predicting date dt
                    y_dt = y_true_spread[mask_dt]
                    valid_y = ~np.isnan(y_dt)
                    if valid_y.any():
                        err_dt = float(
                            np.mean((y_dt[valid_y] < lo_dt[valid_y]) | (y_dt[valid_y] > hi_dt[valid_y]))
                        )
                        nominal_alpha = 1.0 - lvl
                        alpha_t[lvl] = float(
                            np.clip(
                                alpha_t[lvl] + self.aci_gamma * (nominal_alpha - err_dt),
                                0.002,
                                0.60,
                            )
                        )

        # Enforce strict nesting: 50 <= 80 <= 90 <= 95 around point_spread
        sorted_lvls = sorted(self.levels)
        prev_lo = point_spread.copy()
        prev_hi = point_spread.copy()
        for lvl in sorted_lvls:
            lowers[lvl] = np.minimum(lowers[lvl], prev_lo)
            uppers[lvl] = np.maximum(uppers[lvl], prev_hi)
            prev_lo = lowers[lvl]
            prev_hi = uppers[lvl]

        # Confidence score in [0, 1] reflecting staleness, OOD, missing fields, and 90% interval width
        w90 = uppers[ref_lvl] - lowers[ref_lvl]
        stale_pen = 0.25 * np.tanh(
            np.maximum(x_df["days_since_last_trade_filled"].to_numpy(dtype=float), 0.0) / 60.0
        )
        miss_pen = 0.12 * x_df["missing_last_trade"].to_numpy(dtype=float) + 0.15 * x_df["rating_missing"].to_numpy(dtype=float)
        width_pen = 0.22 * np.tanh(w90 / 260.0)
        ood_pen = 0.32 * ood_score
        confidence = np.clip(0.98 - stale_pen - miss_pen - width_pen - ood_pen, 0.01, 0.99)

        return lowers, uppers, confidence, ood_score


def assemble_prediction_dataframe(
    norm_df: pd.DataFrame,
    x_df: pd.DataFrame,
    schedules: list[CashFlowSchedule],
    comp_summaries: list[str],
    point_spread_bps: np.ndarray,
    spread_lowers: dict[float, np.ndarray],
    spread_uppers: dict[float, np.ndarray],
    confidence_score: np.ndarray,
    ood_score: np.ndarray,
    levels: tuple[float, ...] = CONFIDENCE_LEVELS,
    top_drivers: list[str] | None = None,
) -> pd.DataFrame:
    """Convert calibrated spread intervals into exact yield and clean-price outputs."""
    bench = x_df["bench_yield"].to_numpy(dtype=float)
    point_spread_bps = np.maximum(point_spread_bps, -150.0)

    # Construct full quantile matrix of spreads in ascending order:
    # [lo_95, lo_90, lo_80, lo_50, point, hi_50, hi_80, hi_90, hi_95]
    sorted_lvls = sorted(levels)
    cols_lo = [spread_lowers[lvl] for lvl in reversed(sorted_lvls)]
    cols_hi = [spread_uppers[lvl] for lvl in sorted_lvls]
    spread_q_mat = np.column_stack(cols_lo + [point_spread_bps] + cols_hi)
    # Non-crossing repair
    spread_q_mat = np.maximum.accumulate(spread_q_mat, axis=1)

    yield_q_mat = np.maximum(bench[:, None] + spread_q_mat / 10000.0, -0.05)
    mid_idx = len(sorted_lvls)
    pred_yield = yield_q_mat[:, mid_idx]

    clean_prices, mod_durs, convexities = batch_price_from_yields(schedules, pred_yield)
    price_q_mat = batch_exact_price_quantiles(schedules, yield_q_mat)
    # Guarantee point price sits inside the sorted exact price quantiles
    clean_prices = np.clip(clean_prices, price_q_mat[:, mid_idx] - 1e-9, price_q_mat[:, mid_idx] + 1e-9)
    # Re-clamp exact price quantiles monotonically around clean_prices
    price_q_mat[:, mid_idx] = clean_prices
    price_q_mat = np.maximum.accumulate(price_q_mat, axis=1)

    out = pd.DataFrame(
        {
            "instrument_id": norm_df["instrument_id"].to_numpy(),
            "valuation_date": pd.to_datetime(norm_df["valuation_date"]).to_numpy(),
            "benchmark_yield": bench,
            "pred_spread_bps": spread_q_mat[:, mid_idx],
            "pred_yield": pred_yield,
            "pred_clean_price": clean_prices,
            "modified_duration": mod_durs,
            "convexity": convexities,
        }
    )

    n_lvls = len(sorted_lvls)
    for j, lvl in enumerate(sorted_lvls):
        pct = int(round(lvl * 100))
        # In spread_q_mat: descending outer-to-inner for lowers -> index = n_lvls - 1 - j
        # In yield_q_mat: same index for yield_lower, mirror n_lvls + 1 + j for yield_upper
        y_lo_idx = n_lvls - 1 - j
        y_hi_idx = n_lvls + 1 + j
        out[f"yield_lower_{pct}"] = yield_q_mat[:, y_lo_idx]
        out[f"yield_upper_{pct}"] = yield_q_mat[:, y_hi_idx]
        # Exact price quantiles are sorted ascending, so price_lower corresponds to yield_upper!
        out[f"price_lower_{pct}"] = price_q_mat[:, y_lo_idx]
        out[f"price_upper_{pct}"] = price_q_mat[:, y_hi_idx]

    days_stale = x_df["days_since_last_trade_filled"].to_numpy(dtype=float)
    miss_lt = x_df["missing_last_trade"].to_numpy(dtype=float) > 0.5
    miss_rat = x_df["rating_missing"].to_numpy(dtype=float) > 0.5
    unseen_sec = x_df["sector_unseen"].to_numpy(dtype=float) > 0.5

    out["confidence_score"] = confidence_score
    out["ood_flag"] = (ood_score >= 0.45) | unseen_sec
    out["low_confidence_flag"] = confidence_score < 0.50
    out["staleness_flag"] = (days_stale >= 30.0) | miss_lt
    out["missing_data_flag"] = miss_lt | miss_rat | (x_df["issue_size_missing"].to_numpy(dtype=float) > 0.5)
    out["top_drivers"] = top_drivers if top_drivers is not None else ["spread_model"] * len(norm_df)
    out["comparable_bonds"] = comp_summaries

    return out


def compute_monotone_quantile_alphas() -> tuple[float, ...]:
    """Return canonical quantile levels used by the LightGBM spread ensemble."""
    return QUANTILE_ALPHAS
