"""Phase 5 invariant, edge-case, adversarial, leakage, and anti-hardcoding tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.bench.metrics import evaluate_predictions, wilson_lower_bound
from src.config import set_global_seed
from src.data import (
    SchemaValidationError,
    SimulatorConfig,
    assert_no_leakage,
    build_splits,
    generate_sample_dataset,
    simulate_market,
)
from src.models import (
    LastTradeBaseline,
    MarketContext,
    MatrixPricingBaseline,
    SpreadValuationModel,
)
from src.pricing import build_cashflow_schedule, clean_price_from_yield, yield_from_clean_price


@pytest.fixture(scope="module")
def fitted_pipeline():
    set_global_seed(42)
    ds = generate_sample_dataset(seed=42, n_days=400, n_issuers=160, obs_stride_days=5)
    splits = build_splits(ds.observations_df, seed=42)
    ctx = MarketContext(curve_df=ds.curve_df, trades_df=ds.trades_df)
    model = SpreadValuationModel(seed=42, n_estimators=140).fit(
        splits.train_df, cal_df=splits.cal_df, market_context=ctx
    )
    return ds, splits, ctx, model


def test_coverage_invariant_and_calibration_metrics(fitted_pipeline) -> None:
    _, splits, ctx, model = fitted_pipeline
    for name, df_split in (
        ("temporal", splits.temporal_df),
        ("unseen_issuer", splits.unseen_issuer_df),
        ("extreme_illiquidity", splits.extreme_illiquidity_df),
    ):
        pred = model.predict_interval(df_split, market_context=ctx, include_explanations=False)
        m = evaluate_predictions(df_split, pred)
        n = m["n"]
        k = int(round(m["cov_90"] * n))
        w_lb = wilson_lower_bound(k, n, confidence=0.95)

        # Binomial / Wilson statistical check: nominal 90% coverage within 2.5-sigma statistical tolerance
        se_90 = float(np.sqrt(0.90 * 0.10 / max(1, n)))
        tol_90 = max(0.03, 2.5 * se_90)
        assert m["cov_90"] >= 0.90 - tol_90, f"{name}: cov_90={m['cov_90']:.3f} < {0.90 - tol_90:.3f}"
        assert w_lb >= 0.90 - 3.5 * se_90, f"{name}: Wilson 95% lower bound {w_lb:.3f} below bound"
        assert m["binom_pval_90"] >= 0.01 or m["cov_90"] >= 0.89, (
            f"{name}: binomial test rejected 90% coverage (p={m['binom_pval_90']:.4f})"
        )
        assert m["ece"] < 0.08, f"{name}: ECE {m['ece']:.4f} too high"
        assert np.isfinite(m["pinball_loss_bps"]) and m["pinball_loss_bps"] > 0.0
        assert np.isfinite(m["winkler_90_bps"]) and m["winkler_90_bps"] > m["width_90_bps"]


def test_interval_ordering_positivity_and_round_trip(fitted_pipeline) -> None:
    _, splits, ctx, model = fitted_pipeline
    df_test = splits.temporal_df.iloc[:150]
    pred = model.predict_interval(df_test, market_context=ctx, include_explanations=False)

    numeric_cols = pred.select_dtypes(include=[np.number]).columns
    assert np.isfinite(pred[numeric_cols].to_numpy()).all()
    assert (pred["pred_clean_price"] > 0.0).all()

    # Nested intervals & non-crossing in both price and yield space
    for pct_lo, pct_hi in [(95, 90), (90, 80), (80, 50)]:
        assert (pred[f"price_lower_{pct_lo}"] <= pred[f"price_lower_{pct_hi}"] + 1e-9).all()
        assert (pred[f"price_upper_{pct_hi}"] <= pred[f"price_upper_{pct_lo}"] + 1e-9).all()
        assert (pred[f"yield_lower_{pct_lo}"] <= pred[f"yield_lower_{pct_hi}"] + 1e-9).all()
        assert (pred[f"yield_upper_{pct_hi}"] <= pred[f"yield_upper_{pct_lo}"] + 1e-9).all()

    assert (pred["price_lower_50"] <= pred["pred_clean_price"] + 1e-8).all()
    assert (pred["pred_clean_price"] <= pred["price_upper_50"] + 1e-8).all()
    assert (pred["yield_lower_50"] <= pred["pred_yield"] + 1e-8).all()
    assert (pred["pred_yield"] <= pred["yield_upper_50"] + 1e-8).all()

    # Price-yield round-trip within 1e-8 across sample predictions
    for i in range(25):
        row = df_test.iloc[i]
        sched = build_cashflow_schedule(
            valuation_date=row["valuation_date"],
            maturity_date=row["maturity_date"],
            coupon_rate=float(row["coupon_rate"]),
            coupon_freq=int(row["coupon_freq"]),
            day_count=str(row["day_count"]),
            face_value=float(row["face_value"]),
            is_amortizing=bool(row["is_amortizing"]),
            amortization_rate=float(row["amortization_rate"]),
        )
        p_hat = float(pred.iloc[i]["pred_clean_price"])
        y_rt = yield_from_clean_price(sched, p_hat)
        p_rt = clean_price_from_yield(sched, y_rt)
        assert abs(p_rt - p_hat) < 1e-8


def test_uncertainty_monotonicity_staleness_stress_and_ood(fitted_pipeline) -> None:
    _, splits, ctx, model = fitted_pipeline
    base = splits.temporal_df.iloc[[0]].copy()

    # 1) Staleness / missing last trade
    r_fresh = base.assign(days_since_last_trade=1.0)
    r_stale = base.assign(days_since_last_trade=75.0)
    r_miss = base.assign(
        days_since_last_trade=np.nan,
        last_trade_yield=np.nan,
        last_trade_price=np.nan,
        last_trade_date=pd.NaT,
    )
    p_stale = model.predict_interval(
        pd.concat([r_fresh, r_stale, r_miss], ignore_index=True),
        market_context=ctx,
        include_explanations=False,
    )
    w_s = (p_stale["yield_upper_90"] - p_stale["yield_lower_90"]).to_numpy()
    assert w_s[1] >= w_s[0]
    assert w_s[2] >= w_s[1]

    # 2) Stress regime vs calm regime width (same bond evaluated on calm vs stress date)
    calm_date = splits.temporal_df["valuation_date"].iloc[0]
    stress_date = splits.regime_shift_df["valuation_date"].iloc[-1]
    r_calm = base.assign(valuation_date=calm_date, days_since_last_trade=15.0)
    r_stress = base.assign(valuation_date=stress_date, days_since_last_trade=15.0)
    p_reg = model.predict_interval(
        pd.concat([r_calm, r_stress], ignore_index=True),
        market_context=ctx,
        include_explanations=False,
    )
    w_reg = (p_reg["yield_upper_90"] - p_reg["yield_lower_90"]).to_numpy()
    assert w_reg[1] >= w_reg[0], f"Stress width {w_reg[1]} < calm width {w_reg[0]}"

    # 3) OOD features (missing rating + unseen sector + extreme issue size/tenor)
    r_in = base.copy()
    r_ood = base.assign(
        rating="MISSING",
        sector="CryptoInfraUnseen",
        issuer_id="BRAND_NEW_OOD_ISSUER",
        maturity_date=pd.Timestamp(base["valuation_date"].iloc[0]) + pd.Timedelta(days=365 * 28),
        issue_size_cr=5.0,
    )
    p_ood = model.predict_interval(
        pd.concat([r_in, r_ood], ignore_index=True),
        market_context=ctx,
        include_explanations=False,
    )
    w_ood = (p_ood["yield_upper_90"] - p_ood["yield_lower_90"]).to_numpy()
    assert w_ood[1] > w_ood[0]
    assert bool(p_ood.iloc[1]["ood_flag"]) is True
    assert p_ood.iloc[1]["confidence_score"] < p_ood.iloc[0]["confidence_score"]


def test_determinism_and_row_permutation_invariance(fitted_pipeline) -> None:
    _, splits, ctx, model = fitted_pipeline
    batch = splits.temporal_df.iloc[:60].copy()

    p1 = model.predict_interval(batch, market_context=ctx, include_explanations=True)
    p2 = model.predict_interval(batch, market_context=ctx, include_explanations=True)
    assert p1.to_csv(index=False).encode("utf-8") == p2.to_csv(index=False).encode("utf-8")

    # Shuffled row order must yield identical per-row outputs after restoring order
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(batch))
    shuffled = batch.iloc[perm].reset_index(drop=True)
    p_shuf = model.predict_interval(shuffled, market_context=ctx, include_explanations=True)
    inv_perm = np.argsort(perm)
    p_restored = p_shuf.iloc[inv_perm].reset_index(drop=True)

    np.testing.assert_allclose(p1["pred_clean_price"], p_restored["pred_clean_price"], atol=1e-10)
    np.testing.assert_allclose(p1["price_lower_90"], p_restored["price_lower_90"], atol=1e-10)
    np.testing.assert_allclose(p1["price_upper_90"], p_restored["price_upper_90"], atol=1e-10)


def test_edge_cases_batch_and_bond_structures(fitted_pipeline) -> None:
    _, splits, ctx, model = fitted_pipeline
    val_dt = pd.Timestamp(splits.temporal_df["valuation_date"].iloc[0])

    # Empty batch
    empty_df = splits.temporal_df.iloc[0:0].copy()
    p_empty = model.predict_interval(empty_df, market_context=ctx)
    assert len(p_empty) == 0

    # Single-row batch
    p_single = model.predict_interval(splits.temporal_df.iloc[[0]], market_context=ctx)
    assert len(p_single) == 1 and np.isfinite(p_single["pred_clean_price"].iloc[0])

    # Diverse edge cases including duplicate rows, matured, 2-day maturity, zero-coupon, amortizing, missing fields
    edge_df = pd.DataFrame(
        [
            {
                "instrument_id": "ZERO_CPN",
                "valuation_date": val_dt,
                "maturity_date": val_dt + pd.Timedelta(days=1460),
                "coupon_rate": 0.0,
                "coupon_freq": 0,
                "day_count": "ACT/365",
                "rating": "AA",
                "sector": "Energy",
            },
            {
                "instrument_id": "AMORT_BOND",
                "valuation_date": val_dt,
                "maturity_date": val_dt + pd.Timedelta(days=1825),
                "coupon_rate": 0.095,
                "coupon_freq": 4,
                "day_count": "30/360",
                "is_amortizing": True,
                "amortization_rate": 0.10,
                "rating": "A-",
                "sector": "Infra",
            },
            {
                "instrument_id": "NEAR_MAT_2D",
                "valuation_date": val_dt,
                "maturity_date": val_dt + pd.Timedelta(days=2),
                "coupon_rate": 0.085,
                "coupon_freq": 2,
                "day_count": "ACT/365",
                "rating": "AAA",
                "sector": "Banking",
            },
            {
                "instrument_id": "MATURED",
                "valuation_date": val_dt,
                "maturity_date": val_dt - pd.Timedelta(days=5),
                "coupon_rate": 0.085,
                "coupon_freq": 2,
                "day_count": "30/360",
            },
            {
                "instrument_id": "DUP_ROW",
                "valuation_date": val_dt,
                "maturity_date": val_dt + pd.Timedelta(days=1095),
                "coupon_rate": 0.09,
                "coupon_freq": 2,
                "day_count": "30/360",
                "rating": "MISSING_UNSEEN",
                "sector": "UnseenSector",
            },
            {
                "instrument_id": "DUP_ROW",
                "valuation_date": val_dt,
                "maturity_date": val_dt + pd.Timedelta(days=1095),
                "coupon_rate": 0.09,
                "coupon_freq": 2,
                "day_count": "30/360",
                "rating": "MISSING_UNSEEN",
                "sector": "UnseenSector",
            },
        ]
    )
    p_edge = model.predict_interval(edge_df, market_context=ctx)
    assert len(p_edge) == 6
    num_cols = p_edge.select_dtypes(include=[np.number]).columns
    assert np.isfinite(p_edge[num_cols].to_numpy()).all()
    assert (p_edge["pred_clean_price"] > 0.0).all()
    # Near-maturity converges close to par
    assert abs(p_edge.loc[2, "pred_clean_price"] - 100.0) < 0.2
    # Matured returns exact par
    assert p_edge.loc[3, "pred_clean_price"] == 100.0
    # Duplicate rows match exactly
    assert np.isclose(p_edge.loc[4, "pred_clean_price"], p_edge.loc[5, "pred_clean_price"], atol=1e-12)

    # Schema violation raises SchemaValidationError
    with pytest.raises(SchemaValidationError):
        model.predict_interval(pd.DataFrame({"instrument_id": ["ONLY_ID"]}), market_context=ctx)


def test_adversarial_manipulated_print_and_zero_future_leakage(fitted_pipeline) -> None:
    ds, splits, ctx, model = fitted_pipeline
    row = splits.temporal_df.iloc[[0]].copy()

    # 1) Adversarially manipulated last trade (+600 bps spike on 45-day stale trade)
    clean_p = model.predict_interval(
        row.assign(days_since_last_trade=45.0), market_context=ctx, include_explanations=False
    )
    base_lt = float(row["last_trade_yield"].iloc[0])
    if np.isnan(base_lt):
        base_lt = float(clean_p["pred_yield"].iloc[0])
    adv_row = row.assign(days_since_last_trade=45.0, last_trade_yield=base_lt + 0.06)
    adv_p = model.predict_interval(adv_row, market_context=ctx, include_explanations=False)

    # Dampened blend prevents a 600 bps print from moving point spread proportionally
    shift_bps = abs(float(adv_p["pred_spread_bps"].iloc[0] - clean_p["pred_spread_bps"].iloc[0]))
    assert shift_bps < 120.0
    # Interval widens and confidence drops under outlier discrepancy
    assert (
        adv_p["yield_upper_90"].iloc[0] - adv_p["yield_lower_90"].iloc[0]
        > clean_p["yield_upper_90"].iloc[0] - clean_p["yield_lower_90"].iloc[0]
    )
    assert adv_p["confidence_score"].iloc[0] < clean_p["confidence_score"].iloc[0]

    # 2) Zero future leakage: corrupting trades on or after valuation_date must not alter prediction
    val_dt = pd.Timestamp(row["valuation_date"].iloc[0])
    corrupted_trades = ctx.trades_df.copy()
    future_mask = pd.to_datetime(corrupted_trades["trade_date"]) >= val_dt
    corrupted_trades.loc[future_mask, "trade_spread_bps"] += 5000.0
    corrupted_trades.loc[future_mask, "trade_yield"] += 0.50
    corrupted_ctx = MarketContext(curve_df=ctx.curve_df, trades_df=corrupted_trades)

    p_clean = model.predict_interval(row, market_context=ctx, include_explanations=False)
    p_corrupt = model.predict_interval(row, market_context=corrupted_ctx, include_explanations=False)
    np.testing.assert_allclose(p_clean["pred_clean_price"], p_corrupt["pred_clean_price"], atol=1e-12)
    np.testing.assert_allclose(p_clean["price_lower_90"], p_corrupt["price_lower_90"], atol=1e-12)

    # 3) Explicit split non-leakage check
    assert_no_leakage(splits.train_df, splits.cal_df, splits.unseen_issuer_df, require_disjoint_issuers=True)


def test_anti_hardcoding_fresh_shifted_market() -> None:
    fresh_cfg = SimulatorConfig(
        seed=777,
        n_days=280,
        n_issuers=75,
        obs_stride_days=5,
        nss_b0_mean=0.056,
        spread_scale=1.35,
        issuer_latent_std_bps=28.0,
        stress_spread_mult=1.60,
    )
    ds = simulate_market(fresh_cfg)
    splits = build_splits(ds.observations_df, seed=777)
    ctx = MarketContext(curve_df=ds.curve_df, trades_df=ds.trades_df)

    base_a = LastTradeBaseline(seed=777).fit(splits.train_df, market_context=ctx)
    base_b = MatrixPricingBaseline(seed=777).fit(splits.train_df, market_context=ctx)
    main = SpreadValuationModel(seed=777, n_estimators=120).fit(
        splits.train_df, cal_df=splits.cal_df, market_context=ctx
    )

    for df_split in (splits.temporal_df, splits.unseen_issuer_df):
        pm = main.predict_interval(df_split, market_context=ctx, include_explanations=False)
        pa = base_a.predict_interval(df_split, market_context=ctx, include_explanations=False)
        pb = base_b.predict_interval(df_split, market_context=ctx, include_explanations=False)

        mm = evaluate_predictions(df_split, pm)
        ma = evaluate_predictions(df_split, pa)
        mb = evaluate_predictions(df_split, pb)
        assert mm["yield_mae_bps"] < ma["yield_mae_bps"]
        assert mm["yield_mae_bps"] < mb["yield_mae_bps"]
        assert mm["cov_90"] >= 0.85
        assert mm["ece"] < 0.09
