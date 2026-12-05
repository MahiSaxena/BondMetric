"""Leak-free dataset splits for temporal, unseen-issuer, regime-shift, and illiquidity evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import SEED


@dataclass
class EvaluationSplits:
    """Container for strictly leak-free train, calibration, and test evaluation splits."""

    train_df: pd.DataFrame
    cal_df: pd.DataFrame
    temporal_df: pd.DataFrame
    unseen_issuer_df: pd.DataFrame
    regime_shift_df: pd.DataFrame
    extreme_illiquidity_df: pd.DataFrame
    train_end_date: pd.Timestamp
    cal_end_date: pd.Timestamp
    stress_start_date: pd.Timestamp


def assert_no_leakage(
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    require_disjoint_issuers: bool = False,
) -> None:
    """Verify strict temporal ordering and optional issuer disjointness across splits."""
    if len(train_df) == 0 or len(cal_df) == 0 or len(test_df) == 0:
        raise ValueError("Train, calibration, and test splits must all be non-empty.")

    train_max = pd.to_datetime(train_df["valuation_date"]).max()
    cal_min = pd.to_datetime(cal_df["valuation_date"]).min()
    cal_max = pd.to_datetime(cal_df["valuation_date"]).max()
    test_min = pd.to_datetime(test_df["valuation_date"]).min()

    if not (train_max < cal_min):
        raise AssertionError(
            f"Temporal leakage between train and cal: train_max={train_max} >= cal_min={cal_min}"
        )
    if not (cal_max < test_min):
        raise AssertionError(
            f"Temporal leakage between cal and test: cal_max={cal_max} >= test_min={test_min}"
        )

    if require_disjoint_issuers:
        seen = set(train_df["issuer_id"].unique()) | set(cal_df["issuer_id"].unique())
        overlap = seen & set(test_df["issuer_id"].unique())
        if overlap:
            raise AssertionError(
                f"Issuer leakage into unseen-issuer split: {len(overlap)} overlapping issuers"
            )


def build_splits(
    observations_df: pd.DataFrame,
    seed: int = SEED,
    unseen_issuer_frac: float = 0.18,
    illiquid_days_threshold: float = 45.0,
) -> EvaluationSplits:
    """Partition simulated observations into train, calibration, and 4 generalization splits."""
    df = observations_df.copy()
    df["valuation_date"] = pd.to_datetime(df["valuation_date"])

    calm_dates = np.sort(df.loc[df["regime"] == "calm", "valuation_date"].unique())
    stress_dates = np.sort(df.loc[df["regime"] == "stress", "valuation_date"].unique())

    if len(calm_dates) < 10:
        raise ValueError("Insufficient calm dates to construct temporal and calibration splits.")
    if len(stress_dates) < 2:
        raise ValueError("Insufficient stress dates to construct regime-shift split.")

    n_calm = len(calm_dates)
    train_end_idx = int(n_calm * 0.62)
    cal_end_idx = int(n_calm * 0.80)

    train_end_date = pd.Timestamp(calm_dates[train_end_idx])
    cal_end_date = pd.Timestamp(calm_dates[cal_end_idx])
    stress_start_date = pd.Timestamp(stress_dates[0])

    # Hold out a deterministic fraction of issuers across all dates for unseen-issuer testing
    rng = np.random.default_rng(seed)
    all_issuers = np.sort(df["issuer_id"].unique())
    n_unseen = max(5, int(round(len(all_issuers) * unseen_issuer_frac)))
    unseen_issuers = set(rng.choice(all_issuers, size=n_unseen, replace=False))
    is_unseen_issuer = df["issuer_id"].isin(unseen_issuers)

    train_df = df[(df["valuation_date"] <= train_end_date) & (~is_unseen_issuer)].reset_index(drop=True)
    cal_df = df[
        (df["valuation_date"] > train_end_date)
        & (df["valuation_date"] <= cal_end_date)
        & (~is_unseen_issuer)
    ].reset_index(drop=True)

    # Test splits strictly after cal_end_date
    post_cal_calm = (df["valuation_date"] > cal_end_date) & (df["regime"] == "calm")
    temporal_df = df[post_cal_calm & (~is_unseen_issuer)].reset_index(drop=True)
    unseen_issuer_df = df[post_cal_calm & is_unseen_issuer].reset_index(drop=True)
    regime_shift_df = df[df["regime"] == "stress"].reset_index(drop=True)

    # Extreme illiquidity subset across all held-out post-cal calm observations
    # (or all post-cal if calm illiquid subset is small)
    is_extreme_illiq = df["days_since_last_trade"].isna() | (
        df["days_since_last_trade"] >= illiquid_days_threshold
    )
    extreme_illiquidity_df = df[post_cal_calm & is_extreme_illiq].reset_index(drop=True)
    if len(extreme_illiquidity_df) < 100:
        extreme_illiquidity_df = df[
            (df["valuation_date"] > cal_end_date) & is_extreme_illiq
        ].reset_index(drop=True)

    assert_no_leakage(train_df, cal_df, temporal_df, require_disjoint_issuers=False)
    assert_no_leakage(train_df, cal_df, unseen_issuer_df, require_disjoint_issuers=True)
    assert_no_leakage(train_df, cal_df, regime_shift_df, require_disjoint_issuers=False)

    return EvaluationSplits(
        train_df=train_df,
        cal_df=cal_df,
        temporal_df=temporal_df,
        unseen_issuer_df=unseen_issuer_df,
        regime_shift_df=regime_shift_df,
        extreme_illiquidity_df=extreme_illiquidity_df,
        train_end_date=train_end_date,
        cal_end_date=cal_end_date,
        stress_start_date=stress_start_date,
    )
