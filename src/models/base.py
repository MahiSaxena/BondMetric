"""Common valuation model interface and shared market context."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import CONFIDENCE_LEVELS


@dataclass
class MarketContext:
    """Historical benchmark curve and trade tape strictly bounded at query time."""

    curve_df: pd.DataFrame
    trades_df: pd.DataFrame
    default_curve_row: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.curve_df = self.curve_df.copy()
        self.curve_df["date"] = pd.to_datetime(self.curve_df["date"])
        self.curve_df = self.curve_df.sort_values("date", kind="mergesort").reset_index(drop=True)

        self.trades_df = self.trades_df.copy()
        if len(self.trades_df) > 0:
            self.trades_df["trade_date"] = pd.to_datetime(self.trades_df["trade_date"])
            self.trades_df = self.trades_df.sort_values(
                ["trade_date", "instrument_id"], kind="mergesort"
            ).reset_index(drop=True)

        if not self.default_curve_row and len(self.curve_df) > 0:
            last = self.curve_df.iloc[-1]
            self.default_curve_row = {
                "b0": float(last["b0"]),
                "b1": float(last["b1"]),
                "b2": float(last["b2"]),
                "b3": float(last["b3"]),
                "lam1": float(last["lam1"]),
                "lam2": float(last["lam2"]),
                "bench_2y": float(last["bench_2y"]),
                "bench_5y": float(last["bench_5y"]),
                "bench_10y": float(last["bench_10y"]),
                "curve_slope_10_2": float(last["curve_slope_10_2"]),
                "curve_curvature": float(last["curve_curvature"]),
            }


class BaseValuationModel(ABC):
    """Unified interface for baseline and ML fixed-income valuation models."""

    name: str = "base"

    @abstractmethod
    def fit(
        self,
        train_df: pd.DataFrame,
        cal_df: pd.DataFrame | None = None,
        market_context: MarketContext | None = None,
    ) -> "BaseValuationModel":
        """Fit model parameters (and optional conformal calibrator) on historical data."""

    @abstractmethod
    def predict_point(
        self,
        df: pd.DataFrame,
        market_context: MarketContext | None = None,
    ) -> pd.DataFrame:
        """Return point estimates of spread, yield, and clean price."""

    @abstractmethod
    def predict_interval(
        self,
        df: pd.DataFrame,
        levels: tuple[float, ...] = CONFIDENCE_LEVELS,
        market_context: MarketContext | None = None,
        online_aci: bool = False,
        include_explanations: bool = True,
    ) -> pd.DataFrame:
        """Return point estimates, calibrated intervals at requested levels, confidence, and drivers."""

    @staticmethod
    def empty_prediction_frame(levels: tuple[float, ...] = CONFIDENCE_LEVELS) -> pd.DataFrame:
        """Return an empty DataFrame with canonical output columns."""
        cols = [
            "instrument_id",
            "valuation_date",
            "benchmark_yield",
            "pred_spread_bps",
            "pred_yield",
            "pred_clean_price",
            "modified_duration",
            "convexity",
        ]
        for lvl in levels:
            pct = int(round(lvl * 100))
            cols.extend(
                [
                    f"yield_lower_{pct}",
                    f"yield_upper_{pct}",
                    f"price_lower_{pct}",
                    f"price_upper_{pct}",
                ]
            )
        cols.extend(
            [
                "confidence_score",
                "ood_flag",
                "low_confidence_flag",
                "staleness_flag",
                "missing_data_flag",
                "top_drivers",
                "comparable_bonds",
            ]
        )
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in cols})

    @staticmethod
    def ensure_row_order_cols(df: pd.DataFrame) -> np.ndarray:
        """Return original index positions to guarantee permutation-invariant restoration."""
        return np.arange(len(df), dtype=int)
