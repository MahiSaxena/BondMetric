"""Baseline valuation models: Baseline A (Last Trade) and Baseline B (Matrix Pricing)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import CONFIDENCE_LEVELS, SEED
from src.models.base import BaseValuationModel, MarketContext
from src.models.features import build_feature_matrix
from src.models.uncertainty import assemble_prediction_dataframe
from src.pricing.bond_math import batch_price_from_yields


def _tenor_bucket(tenors: np.ndarray) -> np.ndarray:
    return np.digitize(tenors, bins=[1.0, 3.0, 5.0, 8.0])


class LastTradeBaseline(BaseValuationModel):
    """Baseline A: Carry forward last traded spread over benchmark with staleness widening."""

    name = "baseline_a_last_trade"

    def __init__(self, seed: int = SEED) -> None:
        self.seed = seed
        self.fallback_spread_bps: float = 150.0
        self.base_sigma_bps: float = 25.0

    def fit(
        self,
        train_df: pd.DataFrame,
        cal_df: pd.DataFrame | None = None,
        market_context: MarketContext | None = None,
    ) -> "LastTradeBaseline":
        _, x_tr, _, _ = build_feature_matrix(
            train_df, context=market_context, include_explanations=False
        )
        y_true = train_df["true_spread_bps"].to_numpy(dtype=float)
        self.fallback_spread_bps = float(np.nanmedian(y_true))

        has_lt = train_df["last_trade_yield"].notna().to_numpy()
        if has_lt.any():
            lt_spr = (
                train_df.loc[has_lt, "last_trade_yield"].to_numpy(dtype=float)
                - x_tr.loc[has_lt, "bench_yield"].to_numpy(dtype=float)
            ) * 10000.0
            days = np.maximum(
                train_df.loc[has_lt, "days_since_last_trade"].fillna(30.0).to_numpy(dtype=float),
                1.0,
            )
            norm_err = (y_true[has_lt] - lt_spr) / np.sqrt(days)
            self.base_sigma_bps = float(np.clip(np.nanstd(norm_err), 4.0, 60.0))
        return self

    def _raw_predict(
        self, df: pd.DataFrame, market_context: MarketContext | None, include_explanations: bool
    ):
        norm_df, x_df, schedules, comp_summaries = build_feature_matrix(
            df, context=market_context, include_explanations=include_explanations
        )
        if len(norm_df) == 0:
            return norm_df, x_df, schedules, comp_summaries, np.array([]), np.array([]), np.array([])

        last_y = norm_df["last_trade_yield"].to_numpy(dtype=float)
        bench = x_df["bench_yield"].to_numpy(dtype=float)
        has_lt = ~np.isnan(last_y)
        last_spr = np.where(has_lt, (last_y - bench) * 10000.0, self.fallback_spread_bps)
        days = x_df["days_since_last_trade_filled"].to_numpy(dtype=float)
        return norm_df, x_df, schedules, comp_summaries, last_spr, days, has_lt

    def predict_point(
        self, df: pd.DataFrame, market_context: MarketContext | None = None
    ) -> pd.DataFrame:
        norm_df, x_df, schedules, _, pred_spr, _, _ = self._raw_predict(
            df, market_context, include_explanations=False
        )
        if len(norm_df) == 0:
            return pd.DataFrame(
                columns=["instrument_id", "valuation_date", "pred_spread_bps", "pred_yield", "pred_clean_price"]
            )
        bench = x_df["bench_yield"].to_numpy(dtype=float)
        pred_yield = np.maximum(bench + pred_spr / 10000.0, -0.05)
        prices, _, _ = batch_price_from_yields(schedules, pred_yield)
        return pd.DataFrame(
            {
                "instrument_id": norm_df["instrument_id"].to_numpy(),
                "valuation_date": pd.to_datetime(norm_df["valuation_date"]).to_numpy(),
                "pred_spread_bps": pred_spr,
                "pred_yield": pred_yield,
                "pred_clean_price": prices,
            }
        )

    def predict_interval(
        self,
        df: pd.DataFrame,
        levels: tuple[float, ...] = CONFIDENCE_LEVELS,
        market_context: MarketContext | None = None,
        online_aci: bool = False,
        include_explanations: bool = True,
    ) -> pd.DataFrame:
        norm_df, x_df, schedules, comp_summaries, pred_spr, days, has_lt = self._raw_predict(
            df, market_context, include_explanations=include_explanations
        )
        if len(norm_df) == 0:
            return self.empty_prediction_frame(levels)

        sigma = self.base_sigma_bps * np.sqrt(np.maximum(1.0, days)) * np.where(has_lt, 1.0, 1.5)
        lowers = {}
        uppers = {}
        for lvl in levels:
            z = float(norm.ppf(0.5 + 0.5 * lvl))
            lowers[lvl] = pred_spr - z * sigma
            uppers[lvl] = pred_spr + z * sigma

        ood = np.where(has_lt, 0.15, 0.70)
        conf = np.clip(0.85 * np.exp(-days / 90.0) * np.where(has_lt, 1.0, 0.5), 0.05, 0.95)
        drivers = ["last_trade_spread; staleness_days"] * len(norm_df) if include_explanations else None

        return assemble_prediction_dataframe(
            norm_df=norm_df,
            x_df=x_df,
            schedules=schedules,
            comp_summaries=comp_summaries,
            point_spread_bps=pred_spr,
            spread_lowers=lowers,
            spread_uppers=uppers,
            confidence_score=conf,
            ood_score=ood,
            levels=levels,
            top_drivers=drivers,
        )


class MatrixPricingBaseline(BaseValuationModel):
    """Baseline B: Hierarchical Rating x Tenor-Bucket x Sector spread matrix over benchmark."""

    name = "baseline_b_matrix_pricing"

    def __init__(self, seed: int = SEED) -> None:
        self.seed = seed
        self.rts_medians: dict[tuple[str, int, str], float] = {}
        self.rt_medians: dict[tuple[str, int], float] = {}
        self.r_medians: dict[str, float] = {}
        self.global_median: float = 150.0
        self.rt_stds: dict[tuple[str, int], float] = {}
        self.global_std: float = 65.0

    def fit(
        self,
        train_df: pd.DataFrame,
        cal_df: pd.DataFrame | None = None,
        market_context: MarketContext | None = None,
    ) -> "MatrixPricingBaseline":
        df = train_df.copy()
        df["tenor_bucket"] = _tenor_bucket(df["tenor_years"].to_numpy(dtype=float))
        y = df["true_spread_bps"].to_numpy(dtype=float)

        self.global_median = float(np.nanmedian(y))
        self.rts_medians = (
            df.groupby(["rating", "tenor_bucket", "sector"])["true_spread_bps"]
            .median()
            .to_dict()
        )
        self.rt_medians = (
            df.groupby(["rating", "tenor_bucket"])["true_spread_bps"].median().to_dict()
        )
        self.r_medians = df.groupby("rating")["true_spread_bps"].median().to_dict()

        # Estimate residual dispersion per (rating, tenor_bucket)
        preds = self._lookup_matrix(
            df["rating"].to_numpy(),
            df["tenor_bucket"].to_numpy(),
            df["sector"].to_numpy(),
        )
        df["res"] = y - preds
        self.global_std = float(max(15.0, np.nanstd(df["res"])))
        self.rt_stds = (
            df.groupby(["rating", "tenor_bucket"])["res"]
            .std()
            .fillna(self.global_std)
            .clip(lower=15.0)
            .to_dict()
        )
        return self

    def _lookup_matrix(
        self, ratings: np.ndarray, buckets: np.ndarray, sectors: np.ndarray
    ) -> np.ndarray:
        out = np.empty(len(ratings), dtype=float)
        for i in range(len(ratings)):
            r = str(ratings[i])
            b = int(buckets[i])
            s = str(sectors[i])
            val = self.rts_medians.get((r, b, s))
            if val is None:
                val = self.rt_medians.get((r, b))
            if val is None:
                val = self.r_medians.get(r, self.global_median)
            out[i] = float(val)
        return out

    def predict_point(
        self, df: pd.DataFrame, market_context: MarketContext | None = None
    ) -> pd.DataFrame:
        norm_df, x_df, schedules, _ = build_feature_matrix(
            df, context=market_context, include_explanations=False
        )
        if len(norm_df) == 0:
            return pd.DataFrame(
                columns=["instrument_id", "valuation_date", "pred_spread_bps", "pred_yield", "pred_clean_price"]
            )
        buckets = _tenor_bucket(x_df["tenor_years"].to_numpy(dtype=float))
        pred_spr = self._lookup_matrix(
            norm_df["rating"].to_numpy(), buckets, norm_df["sector"].to_numpy()
        )
        bench = x_df["bench_yield"].to_numpy(dtype=float)
        pred_yield = np.maximum(bench + pred_spr / 10000.0, -0.05)
        prices, _, _ = batch_price_from_yields(schedules, pred_yield)
        return pd.DataFrame(
            {
                "instrument_id": norm_df["instrument_id"].to_numpy(),
                "valuation_date": pd.to_datetime(norm_df["valuation_date"]).to_numpy(),
                "pred_spread_bps": pred_spr,
                "pred_yield": pred_yield,
                "pred_clean_price": prices,
            }
        )

    def predict_interval(
        self,
        df: pd.DataFrame,
        levels: tuple[float, ...] = CONFIDENCE_LEVELS,
        market_context: MarketContext | None = None,
        online_aci: bool = False,
        include_explanations: bool = True,
    ) -> pd.DataFrame:
        norm_df, x_df, schedules, comp_summaries = build_feature_matrix(
            df, context=market_context, include_explanations=include_explanations
        )
        if len(norm_df) == 0:
            return self.empty_prediction_frame(levels)

        buckets = _tenor_bucket(x_df["tenor_years"].to_numpy(dtype=float))
        ratings = norm_df["rating"].to_numpy()
        sectors = norm_df["sector"].to_numpy()
        pred_spr = self._lookup_matrix(ratings, buckets, sectors)

        sigmas = np.array(
            [float(self.rt_stds.get((str(ratings[i]), int(buckets[i])), self.global_std)) for i in range(len(norm_df))],
            dtype=float,
        )
        lowers = {}
        uppers = {}
        for lvl in levels:
            z = float(norm.ppf(0.5 + 0.5 * lvl))
            lowers[lvl] = pred_spr - z * sigmas
            uppers[lvl] = pred_spr + z * sigmas

        ood = np.where(norm_df["missing_rating_flag"].to_numpy() | norm_df["unseen_sector_flag"].to_numpy(), 0.60, 0.15)
        conf = np.clip(0.80 - 0.30 * ood, 0.10, 0.90)
        drivers = ["rating_matrix; tenor_bucket; sector_bucket"] * len(norm_df) if include_explanations else None

        return assemble_prediction_dataframe(
            norm_df=norm_df,
            x_df=x_df,
            schedules=schedules,
            comp_summaries=comp_summaries,
            point_spread_bps=pred_spr,
            spread_lowers=lowers,
            spread_uppers=uppers,
            confidence_score=conf,
            ood_score=ood,
            levels=levels,
            top_drivers=drivers,
        )
