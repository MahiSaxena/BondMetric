"""Deterministic fixed-income cash-flow schedule, business-day, and day-count engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import calendar

import numpy as np
import pandas as pd


def _to_date(val: date | pd.Timestamp | str) -> date:
    if isinstance(val, pd.Timestamp):
        return val.date()
    if isinstance(val, date):
        return val
    return pd.Timestamp(val).date()


def _add_months(dt: date, months: int) -> date:
    """Shift a calendar date by an integer number of months, clamping to month-end."""
    total_months = (dt.year * 12 + (dt.month - 1)) + months
    year = total_months // 12
    month = (total_months % 12) + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(dt.day, last_day))


def adjust_business_day(dt: date, convention: str = "modified_following") -> date:
    """Adjust weekend dates using Modified Following (or Following) business-day rule."""
    wd = dt.weekday()  # Mon=0 .. Sun=6
    if wd < 5:
        return dt
    if convention == "following":
        return dt + timedelta(days=7 - wd)
    if convention == "modified_following":
        candidate = dt + timedelta(days=7 - wd)
        if candidate.month != dt.month:
            # Roll backward to Friday if Modified Following crosses a month boundary
            return dt - timedelta(days=wd - 4)
        return candidate
    raise ValueError(f"Unsupported business day convention: {convention}")


def year_fraction(start: date | pd.Timestamp, end: date | pd.Timestamp, day_count: str) -> float:
    """Compute day-count year fraction between start and end under 30/360 or ACT/365."""
    d1 = _to_date(start)
    d2 = _to_date(end)
    if d2 <= d1:
        return 0.0

    dc = day_count.strip().upper().replace("ACT/365F", "ACT/365")
    if dc == "ACT/365":
        return (d2 - d1).days / 365.0
    if dc == "30/360":
        dd1 = min(d1.day, 30)
        dd2 = 30 if (d2.day == 31 and dd1 == 30) else d2.day
        days_360 = 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)
        return max(0.0, days_360 / 360.0)
    raise ValueError(f"Unsupported day_count convention: {day_count}")


@dataclass(frozen=True)
class CashFlowSchedule:
    """Remaining cash-flow schedule and accrued interest at a valuation date."""

    times_years: np.ndarray
    amounts: np.ndarray
    accrued_interest: float
    compounding_freq: int
    is_matured: bool
    remaining_principal: float


def build_cashflow_schedule(
    valuation_date: date | pd.Timestamp | str,
    maturity_date: date | pd.Timestamp | str,
    coupon_rate: float,
    coupon_freq: int,
    day_count: str = "30/360",
    face_value: float = 100.0,
    is_amortizing: bool = False,
    amortization_rate: float = 0.0,
    issue_date: date | pd.Timestamp | str | None = None,
    apply_business_day_adj: bool = True,
) -> CashFlowSchedule:
    """Generate deterministic remaining cash flows and accrued interest.

    Args:
        valuation_date: Settlement / valuation date.
        maturity_date: Contractual bond maturity date.
        coupon_rate: Annual coupon rate in decimal (e.g., 0.085 for 8.5%).
        coupon_freq: Coupon payments per year (0 for zero-coupon, or 1, 2, 4, 12).
        day_count: Day-count convention ("30/360" or "ACT/365").
        face_value: Par/notional value (default 100.0).
        is_amortizing: Whether principal amortizes over remaining coupon dates.
        amortization_rate: Fraction of initial face redeemed per coupon period (in [0, 1)).
        issue_date: Optional issue date to bound schedule generation.
        apply_business_day_adj: Apply Modified Following business-day adjustment.

    Returns:
        CashFlowSchedule with sorted times_years > 0, cash-flow amounts, and accrued interest.
    """
    val_dt = _to_date(valuation_date)
    mat_dt = _to_date(maturity_date)
    iss_dt = _to_date(issue_date) if issue_date is not None and not pd.isna(issue_date) else None

    if mat_dt <= val_dt:
        return CashFlowSchedule(
            times_years=np.array([], dtype=float),
            amounts=np.array([], dtype=float),
            accrued_interest=0.0,
            compounding_freq=max(1, int(coupon_freq)) if coupon_freq else 2,
            is_matured=True,
            remaining_principal=face_value,
        )

    # Zero-coupon bond
    if coupon_freq == 0:
        t_mat = max(year_fraction(val_dt, mat_dt, day_count), 1.0 / 365.0)
        return CashFlowSchedule(
            times_years=np.array([t_mat], dtype=float),
            amounts=np.array([float(face_value)], dtype=float),
            accrued_interest=0.0,
            compounding_freq=2,  # Standard semiannual yield convention for zero-coupon bonds
            is_matured=False,
            remaining_principal=float(face_value),
        )

    step_months = 12 // coupon_freq
    # Generate unadjusted schedule backwards from maturity date until <= val_dt
    unadj_dates: list[date] = [mat_dt]
    k = 1
    while True:
        prev_dt = _add_months(mat_dt, -k * step_months)
        unadj_dates.append(prev_dt)
        if prev_dt <= val_dt or (iss_dt is not None and prev_dt <= iss_dt):
            break
        k += 1
        if k > 1200:  # Guard against pathological dates (>100y monthly)
            break

    unadj_dates.reverse()
    if apply_business_day_adj:
        # Keep contractual maturity exact or adjusted; adjust intermediate coupon dates
        sched_dates = [adjust_business_day(d) if d != mat_dt else d for d in unadj_dates]
    else:
        sched_dates = unadj_dates

    # Identify prior coupon date (last date <= val_dt) and future coupon dates (> val_dt)
    past_dates = [d for d in sched_dates if d <= val_dt]
    future_dates = [d for d in sched_dates if d > val_dt]
    if not future_dates:
        future_dates = [mat_dt]

    prev_coupon_dt = past_dates[-1] if past_dates else (iss_dt or _add_months(future_dates[0], -step_months))
    next_coupon_dt = future_dates[0]

    # Accrued interest uses consistent day-count within the current coupon period
    period_dcf = year_fraction(prev_coupon_dt, next_coupon_dt, day_count)
    elapsed_dcf = year_fraction(prev_coupon_dt, val_dt, day_count)
    if iss_dt is not None and val_dt <= iss_dt:
        elapsed_dcf = 0.0

    # For amortizing bonds, compute full remaining principal across future periods
    n_future = len(future_dates)
    if is_amortizing and amortization_rate > 0.0 and n_future > 1:
        # Each pre-maturity coupon pays down amortization_rate * face_value, capped so final > 0
        per_period_amort = min(
            face_value * amortization_rate,
            face_value * 0.90 / max(1, n_future - 1),
        )
        principals_paid = np.full(n_future, per_period_amort, dtype=float)
        principals_paid[-1] = face_value - per_period_amort * (n_future - 1)
    else:
        principals_paid = np.zeros(n_future, dtype=float)
        principals_paid[-1] = face_value

    # Outstanding principal before each future coupon
    outstanding = np.empty(n_future, dtype=float)
    running = float(face_value)
    for idx in range(n_future):
        outstanding[idx] = running
        running -= principals_paid[idx]

    # Cash flows at each future date
    times = np.empty(n_future, dtype=float)
    amounts = np.empty(n_future, dtype=float)
    period_coupon_rate = coupon_rate / coupon_freq

    for idx, cf_dt in enumerate(future_dates):
        t = year_fraction(val_dt, cf_dt, day_count)
        # Ensure strictly positive discounting time for immediate next-day cash flows
        times[idx] = max(t, 1e-5)
        coupon_amt = outstanding[idx] * period_coupon_rate
        amounts[idx] = coupon_amt + principals_paid[idx]

    # Accrued interest on current outstanding principal
    if period_dcf > 0.0 and elapsed_dcf > 0.0:
        accrued = outstanding[0] * period_coupon_rate * min(elapsed_dcf / period_dcf, 1.0)
    else:
        accrued = 0.0

    return CashFlowSchedule(
        times_years=times,
        amounts=amounts,
        accrued_interest=float(accrued),
        compounding_freq=int(coupon_freq),
        is_matured=False,
        remaining_principal=float(face_value),
    )
