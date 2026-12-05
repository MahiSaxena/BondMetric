"""Tests for Phase 1 data layer: simulation, schema validation, loading, and leak-free splits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import (
    SchemaValidationError,
    SimulatorConfig,
    assert_no_leakage,
    build_splits,
    generate_sample_dataset,
    load_instruments,
    nss_yield,
    save_outputs,
    simulate_market,
    validate_instruments_df,
)


def test_nss_yield_positivity_and_limit() -> None:
    y_short = nss_yield(1e-6, 0.072, -0.01, 0.004, 0.002)
    y_long = nss_yield(10.0, 0.072, -0.01, 0.004, 0.002)
    assert np.isfinite(y_short) and np.isfinite(y_long)
    assert y_short > 0.0 and y_long > 0.0


def test_simulator_determinism_and_causality() -> None:
    ds1 = simulate_market(SimulatorConfig(seed=42, n_days=160, n_issuers=40, obs_stride_days=5))
    ds2 = simulate_market(SimulatorConfig(seed=42, n_days=160, n_issuers=40, obs_stride_days=5))

    pd.testing.assert_frame_equal(ds1.curve_df, ds2.curve_df)
    pd.testing.assert_frame_equal(ds1.bonds_df, ds2.bonds_df)
    pd.testing.assert_frame_equal(ds1.trades_df, ds2.trades_df)
    pd.testing.assert_frame_equal(ds1.observations_df, ds2.observations_df)

    # Strict causality: every last_trade_date must be strictly before valuation_date
    obs = ds1.observations_df
    has_prev = obs["last_trade_date"].notna()
    assert has_prev.any()
    assert (obs.loc[has_prev, "last_trade_date"] < obs.loc[has_prev, "valuation_date"]).all()
    assert (obs.loc[has_prev, "days_since_last_trade"] >= 1.0).all()


def test_splits_leakage_and_coverage_of_regimes() -> None:
    ds = generate_sample_dataset(seed=42, n_days=320, n_issuers=80, obs_stride_days=5)
    splits = build_splits(ds.observations_df, seed=42)

    assert len(splits.train_df) > 0
    assert len(splits.cal_df) > 0
    assert len(splits.temporal_df) > 0
    assert len(splits.unseen_issuer_df) > 0
    assert len(splits.regime_shift_df) > 0
    assert len(splits.extreme_illiquidity_df) > 0

    assert (splits.regime_shift_df["regime"] == "stress").all()
    assert (splits.temporal_df["regime"] == "calm").all()
    assert_no_leakage(splits.train_df, splits.cal_df, splits.unseen_issuer_df, require_disjoint_issuers=True)


def test_schema_validation_missing_optional_and_edge_cases(tmp_path) -> None:
    # Minimal required columns only
    df = pd.DataFrame(
        {
            "instrument_id": ["B1", "B1", "B2"],  # includes duplicate row
            "valuation_date": ["2025-01-15", "2025-01-15", "2025-01-15"],
            "maturity_date": ["2029-01-15", "2029-01-15", "2025-01-10"],  # includes matured bond
            "coupon_rate": [0.085, 0.085, 0.0],
            "coupon_freq": [2, 2, 0],
            "day_count": ["30/360", "30/360", "ACT/365F"],
        }
    )
    val = validate_instruments_df(df)
    assert len(val) == 3
    assert val["missing_rating_flag"].all()
    assert val["missing_last_trade_flag"].all()
    assert val.loc[2, "day_count"] == "ACT/365"

    # Empty batch
    empty_val = validate_instruments_df(df.iloc[0:0])
    assert len(empty_val) == 0

    # Round-trip CSV and Parquet loading
    csv_path = tmp_path / "in.csv"
    pq_path = tmp_path / "in.parquet"
    df.to_csv(csv_path, index=False)
    df.to_parquet(pq_path, index=False)
    assert len(load_instruments(csv_path)) == 3
    assert len(load_instruments(pq_path)) == 3

    out_csv = save_outputs(val, tmp_path / "out.csv")
    assert out_csv.exists()


def test_schema_validation_errors() -> None:
    bad_missing_col = pd.DataFrame({"instrument_id": ["B1"]})
    with pytest.raises(SchemaValidationError, match="Missing required columns"):
        validate_instruments_df(bad_missing_col)

    bad_freq = pd.DataFrame(
        {
            "instrument_id": ["B1"],
            "valuation_date": ["2025-01-15"],
            "maturity_date": ["2029-01-15"],
            "coupon_rate": [0.08],
            "coupon_freq": [3],
            "day_count": ["30/360"],
        }
    )
    with pytest.raises(SchemaValidationError, match="coupon_freq"):
        validate_instruments_df(bad_freq)

    bad_dc = bad_freq.copy()
    bad_dc["coupon_freq"] = 2
    bad_dc["day_count"] = "ACT/360"
    with pytest.raises(SchemaValidationError, match="day_count"):
        validate_instruments_df(bad_dc)
