"""Tests for Phase 3 valuation models: Baselines A/B, LightGBM spread model, and CQR/ACI."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import build_splits, generate_sample_dataset
from src.models import (
    LastTradeBaseline,
    MarketContext,
    MatrixPricingBaseline,
    SpreadValuationModel,
)


def test_models_fit_predict_and_beat_baselines() -> None:
    ds = generate_sample_dataset(seed=42, n_days=320, n_issuers=90, obs_stride_days=5)
    splits = build_splits(ds.observations_df, seed=42)
    ctx = MarketContext(curve_df=ds.curve_df, trades_df=ds.trades_df)

    base_a = LastTradeBaseline().fit(splits.train_df, market_context=ctx)
    base_b = MatrixPricingBaseline().fit(splits.train_df, market_context=ctx)
    main = SpreadValuationModel(n_estimators=120).fit(
        splits.train_df, cal_df=splits.cal_df, market_context=ctx
    )

    for name, df_split in (
        ("temporal", splits.temporal_df),
        ("unseen_issuer", splits.unseen_issuer_df),
        ("illiquid", splits.extreme_illiquidity_df),
    ):
        pred_a = base_a.predict_interval(df_split, market_context=ctx, include_explanations=False)
        pred_b = base_b.predict_interval(df_split, market_context=ctx, include_explanations=False)
        pred_m = main.predict_interval(df_split, market_context=ctx, include_explanations=True)

        y_true = df_split["true_yield"].to_numpy(dtype=float)
        mae_a = float(np.mean(np.abs(pred_a["pred_yield"] - y_true)) * 10000.0)
        mae_b = float(np.mean(np.abs(pred_b["pred_yield"] - y_true)) * 10000.0)
        mae_m = float(np.mean(np.abs(pred_m["pred_yield"] - y_true)) * 10000.0)

        assert mae_m < mae_a, f"{name}: model MAE {mae_m:.1f} not < Baseline A {mae_a:.1f}"
        assert mae_m < mae_b, f"{name}: model MAE {mae_m:.1f} not < Baseline B {mae_b:.1f}"

        cov90 = float(
            np.mean((y_true >= pred_m["yield_lower_90"]) & (y_true <= pred_m["yield_upper_90"]))
        )
        assert cov90 >= 0.86, f"{name}: 90% coverage too low ({cov90:.3f})"

        # Interval ordering and nesting invariants
        assert (pred_m["price_lower_95"] <= pred_m["price_lower_90"]).all()
        assert (pred_m["price_lower_90"] <= pred_m["price_lower_80"]).all()
        assert (pred_m["price_lower_80"] <= pred_m["price_lower_50"]).all()
        assert (pred_m["price_lower_50"] <= pred_m["pred_clean_price"] + 1e-8).all()
        assert (pred_m["pred_clean_price"] <= pred_m["price_upper_50"] + 1e-8).all()
        assert (pred_m["price_upper_50"] <= pred_m["price_upper_80"]).all()
        assert (pred_m["price_upper_80"] <= pred_m["price_upper_90"]).all()
        assert (pred_m["price_upper_90"] <= pred_m["price_upper_95"]).all()


def test_aci_improves_regime_shift_coverage() -> None:
    ds = generate_sample_dataset(seed=42, n_days=340, n_issuers=90, obs_stride_days=5)
    splits = build_splits(ds.observations_df, seed=42)
    ctx = MarketContext(curve_df=ds.curve_df, trades_df=ds.trades_df)
    main = SpreadValuationModel(n_estimators=120, aci_gamma=0.08).fit(
        splits.train_df, cal_df=splits.cal_df, market_context=ctx
    )

    y_stress = splits.regime_shift_df["true_yield"].to_numpy(dtype=float)
    pred_no_aci = main.predict_interval(
        splits.regime_shift_df, market_context=ctx, online_aci=False, include_explanations=False
    )
    pred_aci = main.predict_interval(
        splits.regime_shift_df, market_context=ctx, online_aci=True, include_explanations=False
    )

    cov_no = float(
        np.mean(
            (y_stress >= pred_no_aci["yield_lower_90"]) & (y_stress <= pred_no_aci["yield_upper_90"])
        )
    )
    cov_aci = float(
        np.mean((y_stress >= pred_aci["yield_lower_90"]) & (y_stress <= pred_aci["yield_upper_90"]))
    )
    assert cov_aci >= cov_no - 0.01
    assert cov_aci >= 0.80


def test_rating_monotonicity_and_uncertainty_monotonicity() -> None:
    ds = generate_sample_dataset(seed=42, n_days=220, n_issuers=60, obs_stride_days=5)
    splits = build_splits(ds.observations_df, seed=42)
    ctx = MarketContext(curve_df=ds.curve_df, trades_df=ds.trades_df)
    main = SpreadValuationModel(n_estimators=100).fit(
        splits.train_df, cal_df=splits.cal_df, market_context=ctx
    )

    base_row = splits.temporal_df.iloc[[0]].copy()
    # 1) Rating monotonicity: worse rating -> non-decreasing spread
    ratings = ["AAA", "AA", "A", "BBB", "BB"]
    rows_r = pd.concat([base_row.assign(rating=r) for r in ratings], ignore_index=True)
    pred_r = main.predict_interval(rows_r, market_context=ctx, include_explanations=False)
    spreads = pred_r["pred_spread_bps"].to_numpy()
    assert np.all(np.diff(spreads) >= -1e-6), f"Non-monotonic spreads across ratings: {spreads}"

    # 2) Staleness uncertainty monotonicity
    fresh = base_row.assign(days_since_last_trade=1.0, missing_last_trade_flag=False)
    stale = base_row.assign(days_since_last_trade=90.0, missing_last_trade_flag=False)
    no_trade = base_row.assign(
        days_since_last_trade=np.nan,
        last_trade_yield=np.nan,
        last_trade_price=np.nan,
        last_trade_date=pd.NaT,
    )
    pred_s = main.predict_interval(
        pd.concat([fresh, stale, no_trade], ignore_index=True),
        market_context=ctx,
        include_explanations=False,
    )
    w_yield = (pred_s["yield_upper_90"] - pred_s["yield_lower_90"]).to_numpy()
    assert w_yield[1] >= w_yield[0]
    assert w_yield[2] >= w_yield[1]
