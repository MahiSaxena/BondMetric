"""Tests for Phase 2 pricing core: cash flows, day-count, YTM solver, duration, and quantiles."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.pricing import (
    adjust_business_day,
    build_cashflow_schedule,
    clean_price_from_yield,
    delta_price_interval_from_yield,
    duration_and_convexity,
    exact_price_quantiles_from_yield_quantiles,
    price_bond,
    year_fraction,
    yield_from_clean_price,
)


def test_business_day_modified_following_month_boundary() -> None:
    # 2024-11-30 is Saturday; Following would cross into Dec 2 (Monday), so Mod Following -> Fri Nov 29
    assert adjust_business_day(date(2024, 11, 30), "modified_following") == date(2024, 11, 29)
    # 2025-01-18 is Saturday -> Monday 2025-01-20
    assert adjust_business_day(date(2025, 1, 18), "modified_following") == date(2025, 1, 20)


def test_day_count_conventions() -> None:
    assert np.isclose(year_fraction(date(2025, 1, 15), date(2025, 7, 15), "30/360"), 0.5)
    assert np.isclose(year_fraction(date(2025, 1, 1), date(2025, 7, 2), "ACT/365"), 182 / 365.0)


@pytest.mark.parametrize(
    "coupon_rate,coupon_freq,day_count,is_amortizing,ytm",
    [
        (0.085, 2, "30/360", False, 0.092),
        (0.095, 1, "ACT/365", False, 0.081),
        (0.0, 0, "ACT/365", False, 0.075),
        (0.105, 4, "30/360", True, 0.112),
        (0.050, 2, "ACT/365", False, -0.020),  # negative yield
        (0.120, 2, "30/360", False, 0.450),   # extreme high yield
    ],
)
def test_price_yield_round_trip_within_1e8(
    coupon_rate: float,
    coupon_freq: int,
    day_count: str,
    is_amortizing: bool,
    ytm: float,
) -> None:
    sched = build_cashflow_schedule(
        valuation_date=date(2025, 3, 10),
        maturity_date=date(2029, 9, 15),
        coupon_rate=coupon_rate,
        coupon_freq=coupon_freq,
        day_count=day_count,
        is_amortizing=is_amortizing,
        amortization_rate=0.08 if is_amortizing else 0.0,
    )
    p_clean = clean_price_from_yield(sched, ytm)
    assert np.isfinite(p_clean) and p_clean > 0.0

    y_solved = yield_from_clean_price(sched, p_clean, initial_guess=0.08)
    p_round_trip = clean_price_from_yield(sched, y_solved)
    assert abs(p_round_trip - p_clean) < 1e-8
    assert abs(y_solved - ytm) < 1e-8


def test_price_yield_monotonicity_and_duration() -> None:
    sched = build_cashflow_schedule(
        valuation_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_rate=0.085,
        coupon_freq=2,
        day_count="30/360",
    )
    yields = np.linspace(0.02, 0.25, 15)
    prices = [clean_price_from_yield(sched, float(y)) for y in yields]
    assert all(prices[i] > prices[i + 1] for i in range(len(prices) - 1))

    mod_d, mac_d, conv = duration_and_convexity(sched, 0.085)
    assert 0.0 < mod_d < mac_d < 5.1
    assert conv > 0.0


def test_pull_to_par_and_near_maturity_and_matured() -> None:
    # As valuation date approaches maturity, clean price converges smoothly to 100.0
    mat = date(2026, 6, 15)
    errors = []
    for days_left in (180, 30, 5, 1):
        val = date.fromordinal(mat.toordinal() - days_left)
        sched = build_cashflow_schedule(
            valuation_date=val,
            maturity_date=mat,
            coupon_rate=0.11,
            coupon_freq=2,
            day_count="ACT/365",
        )
        p = clean_price_from_yield(sched, 0.075)
        errors.append(abs(p - 100.0))
    assert errors[-1] < errors[0]
    assert errors[-1] < 0.05

    # Matured bond returns par cleanly without NaN
    sched_matured = build_cashflow_schedule(
        valuation_date=date(2026, 6, 20),
        maturity_date=mat,
        coupon_rate=0.085,
        coupon_freq=2,
        day_count="30/360",
    )
    res = price_bond(sched_matured, 0.08)
    assert res.clean_price == 100.0
    assert res.modified_duration == 0.0


def test_exact_vs_delta_price_quantiles_ordering() -> None:
    sched = build_cashflow_schedule(
        valuation_date=date(2025, 2, 10),
        maturity_date=date(2031, 2, 10),
        coupon_rate=0.09,
        coupon_freq=2,
        day_count="30/360",
    )
    yq = np.array([0.070, 0.080, 0.090, 0.100, 0.115])
    pq = exact_price_quantiles_from_yield_quantiles(sched, yq)
    assert np.all(np.diff(pq) >= 0.0)
    # Exact price at median yield equals clean_price_from_yield(0.090)
    assert np.isclose(pq[2], clean_price_from_yield(sched, 0.090), atol=1e-8)

    d_lo, d_hi = delta_price_interval_from_yield(sched, 0.090, 0.070, 0.115, include_convexity=True)
    assert abs(d_lo - pq[0]) < 0.15
    assert abs(d_hi - pq[-1]) < 0.15
