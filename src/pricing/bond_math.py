"""Bond pricing, YTM root-finding (Newton + bisection fallback), duration, and convexity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.pricing.schedule import CashFlowSchedule


@dataclass(frozen=True)
class BondPricingResult:
    """Complete deterministic valuation summary for a single bond."""

    clean_price: float
    dirty_price: float
    accrued_interest: float
    ytm: float
    modified_duration: float
    macaulay_duration: float
    convexity: float


def dirty_price_from_yield(schedule: CashFlowSchedule, ytm: float) -> float:
    """Compute dirty price given a cash-flow schedule and annualized yield."""
    if schedule.is_matured or len(schedule.times_years) == 0:
        return float(schedule.remaining_principal)

    m = schedule.compounding_freq
    base = 1.0 + ytm / m
    if base <= 1e-8:
        raise ValueError(f"Yield {ytm:.6f} makes compounding factor 1 + y/{m} <= 0.")

    df = np.power(base, -m * schedule.times_years)
    return float(np.dot(schedule.amounts, df))


def clean_price_from_yield(schedule: CashFlowSchedule, ytm: float) -> float:
    """Compute clean price (dirty price minus accrued interest) from yield."""
    if schedule.is_matured or len(schedule.times_years) == 0:
        return float(schedule.remaining_principal)
    return dirty_price_from_yield(schedule, ytm) - schedule.accrued_interest


def _dirty_price_and_deriv(schedule: CashFlowSchedule, ytm: float) -> tuple[float, float]:
    """Compute dirty price and first derivative dP/dy."""
    m = schedule.compounding_freq
    base = 1.0 + ytm / m
    t = schedule.times_years
    cf = schedule.amounts
    df = np.power(base, -m * t)
    price = float(np.dot(cf, df))
    dprice = float(-np.dot(cf * t, df) / base)
    return price, dprice


def yield_from_dirty_price(
    schedule: CashFlowSchedule,
    target_dirty_price: float,
    initial_guess: float = 0.08,
    tol: float = 1e-11,
    max_iter: int = 80,
) -> float:
    """Solve for YTM from dirty price using safeguarded Newton-Raphson with bisection fallback."""
    if schedule.is_matured or len(schedule.times_years) == 0:
        return 0.0
    if target_dirty_price <= 0.0 or not np.isfinite(target_dirty_price):
        raise ValueError(f"Target dirty price must be positive and finite; got {target_dirty_price}")

    m = schedule.compounding_freq
    y_lo = max(-0.90 * m, -0.80)
    y_hi = 5.0

    def f(y: float) -> float:
        return dirty_price_from_yield(schedule, y) - target_dirty_price

    f_lo = f(y_lo)
    f_hi = f(y_hi)
    # Expand upper bracket if extreme negative/low price implies yield > 500%
    while f_hi > 0.0 and y_hi < 100.0:
        y_hi *= 2.0
        f_hi = f(y_hi)
    # Expand lower bracket toward -m if needed
    while f_lo < 0.0 and y_lo > -0.99 * m:
        y_lo = 0.5 * (y_lo - 0.995 * m)
        f_lo = f(y_lo)

    if f_lo < 0.0 or f_hi > 0.0:
        raise ValueError(
            f"Could not bracket YTM for dirty price {target_dirty_price:.6f} "
            f"(f({y_lo:.3f})={f_lo:.4f}, f({y_hi:.3f})={f_hi:.4f})."
        )

    y = float(np.clip(initial_guess, y_lo + 1e-4, y_hi - 1e-4))
    for _ in range(max_iter):
        p, dp = _dirty_price_and_deriv(schedule, y)
        diff = p - target_dirty_price
        if abs(diff) <= tol:
            return float(y)

        # Tighten bracket
        if diff > 0.0:
            y_lo = y
        else:
            y_hi = y

        # Safeguarded Newton step
        newton_ok = False
        if abs(dp) > 1e-14:
            y_cand = y - diff / dp
            if y_lo < y_cand < y_hi:
                y = y_cand
                newton_ok = True
        if not newton_ok:
            y = 0.5 * (y_lo + y_hi)

        if (y_hi - y_lo) <= tol:
            return float(y)

    return float(0.5 * (y_lo + y_hi))


def yield_from_clean_price(
    schedule: CashFlowSchedule,
    target_clean_price: float,
    initial_guess: float = 0.08,
    tol: float = 1e-11,
    max_iter: int = 80,
) -> float:
    """Solve for YTM given a clean price."""
    if schedule.is_matured or len(schedule.times_years) == 0:
        return 0.0
    if target_clean_price <= 0.0 or not np.isfinite(target_clean_price):
        raise ValueError(f"Target clean price must be positive and finite; got {target_clean_price}")
    target_dirty = target_clean_price + schedule.accrued_interest
    return yield_from_dirty_price(
        schedule,
        target_dirty_price=target_dirty,
        initial_guess=initial_guess,
        tol=tol,
        max_iter=max_iter,
    )


def duration_and_convexity(schedule: CashFlowSchedule, ytm: float) -> tuple[float, float, float]:
    """Compute (modified_duration, macaulay_duration, convexity) at the given yield."""
    if schedule.is_matured or len(schedule.times_years) == 0:
        return 0.0, 0.0, 0.0

    m = schedule.compounding_freq
    base = 1.0 + ytm / m
    if base <= 1e-8:
        raise ValueError(f"Invalid yield {ytm:.6f} for compounding_freq={m}")

    t = schedule.times_years
    cf = schedule.amounts
    df = np.power(base, -m * t)
    dirty = float(np.dot(cf, df))
    if dirty <= 0.0:
        return 0.0, 0.0, 0.0

    d1 = float(np.dot(cf * t, df) / base)
    mod_dur = d1 / dirty
    mac_dur = mod_dur * base

    d2 = float(np.dot(cf * t * (t + 1.0 / m), df) / (base * base))
    convexity = d2 / dirty
    return float(mod_dur), float(mac_dur), float(convexity)


def price_bond(schedule: CashFlowSchedule, ytm: float) -> BondPricingResult:
    """Return full clean/dirty price, accrued interest, and risk sensitivities at ytm."""
    dirty = dirty_price_from_yield(schedule, ytm)
    clean = dirty - schedule.accrued_interest
    mod_d, mac_d, conv = duration_and_convexity(schedule, ytm)
    return BondPricingResult(
        clean_price=float(clean),
        dirty_price=float(dirty),
        accrued_interest=float(schedule.accrued_interest),
        ytm=float(ytm),
        modified_duration=mod_d,
        macaulay_duration=mac_d,
        convexity=conv,
    )


def exact_price_quantiles_from_yield_quantiles(
    schedule: CashFlowSchedule,
    yield_quantiles: np.ndarray | list[float],
) -> np.ndarray:
    """Map sorted yield quantiles exactly to clean price quantiles (order reverses cleanly)."""
    yq = np.asarray(yield_quantiles, dtype=float)
    if schedule.is_matured or len(schedule.times_years) == 0:
        return np.full_like(yq, float(schedule.remaining_principal), dtype=float)

    m = schedule.compounding_freq
    bases = np.maximum(1.0 + yq / m, 1e-6)  # (Q,)
    # Vectorized matrix evaluation: (Q, N_cf)
    exponents = -m * schedule.times_years[None, :]
    dfs = np.power(bases[:, None], exponents)
    dirty_prices = dfs @ schedule.amounts
    clean_prices = np.maximum(dirty_prices - schedule.accrued_interest, 1e-4)
    # Yield is monotonically decreasing -> price is monotonically increasing when reversed
    return np.sort(clean_prices)


def delta_price_interval_from_yield(
    schedule: CashFlowSchedule,
    point_yield: float,
    yield_low: float,
    yield_high: float,
    include_convexity: bool = True,
) -> tuple[float, float]:
    """Approximate price interval via first-order (and optional second-order) Taylor expansion."""
    res = price_bond(schedule, point_yield)
    dy_lo = yield_high - point_yield  # higher yield -> lower price
    dy_hi = yield_low - point_yield   # lower yield -> higher price
    p0 = res.dirty_price
    if include_convexity:
        p_lo = p0 * (1.0 - res.modified_duration * dy_lo + 0.5 * res.convexity * dy_lo * dy_lo)
        p_hi = p0 * (1.0 - res.modified_duration * dy_hi + 0.5 * res.convexity * dy_hi * dy_hi)
    else:
        p_lo = p0 * (1.0 - res.modified_duration * dy_lo)
        p_hi = p0 * (1.0 - res.modified_duration * dy_hi)
    return float(max(1e-4, p_lo - res.accrued_interest)), float(
        max(1e-4, p_hi - res.accrued_interest)
    )


def _schedule_key(
    val_dt: object,
    mat_dt: object,
    coupon_rate: float,
    coupon_freq: int,
    day_count: str,
    face_value: float,
    is_amortizing: bool,
    amortization_rate: float,
) -> tuple:
    return (
        str(val_dt)[:10],
        str(mat_dt)[:10],
        round(float(coupon_rate), 8),
        int(coupon_freq),
        str(day_count),
        round(float(face_value), 6),
        bool(is_amortizing),
        round(float(amortization_rate), 6),
    )


def batch_build_schedules(
    df: object,
) -> list[CashFlowSchedule]:
    """Build (with memoization) CashFlowSchedule objects for every row in an instruments DataFrame."""
    from src.pricing.schedule import build_cashflow_schedule

    cache: dict[tuple, CashFlowSchedule] = {}
    schedules: list[CashFlowSchedule] = []

    val_dates = df["valuation_date"].to_numpy()
    mat_dates = df["maturity_date"].to_numpy()
    coupons = df["coupon_rate"].to_numpy(dtype=float)
    freqs = df["coupon_freq"].to_numpy(dtype=int)
    dcs = df["day_count"].to_numpy()
    faces = df["face_value"].to_numpy(dtype=float) if "face_value" in df.columns else np.full(len(df), 100.0)
    amorts = df["is_amortizing"].to_numpy(dtype=bool) if "is_amortizing" in df.columns else np.zeros(len(df), dtype=bool)
    arates = df["amortization_rate"].to_numpy(dtype=float) if "amortization_rate" in df.columns else np.zeros(len(df), dtype=float)

    for i in range(len(df)):
        key = _schedule_key(
            val_dates[i], mat_dates[i], coupons[i], freqs[i], dcs[i], faces[i], amorts[i], arates[i]
        )
        sched = cache.get(key)
        if sched is None:
            sched = build_cashflow_schedule(
                valuation_date=val_dates[i],
                maturity_date=mat_dates[i],
                coupon_rate=float(coupons[i]),
                coupon_freq=int(freqs[i]),
                day_count=str(dcs[i]),
                face_value=float(faces[i]),
                is_amortizing=bool(amorts[i]),
                amortization_rate=float(arates[i]),
            )
            cache[key] = sched
        schedules.append(sched)
    return schedules


def batch_price_from_yields(
    schedules: list[CashFlowSchedule],
    yields: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized-per-schedule clean price, modified duration, and convexity for a batch."""
    n = len(schedules)
    clean_prices = np.empty(n, dtype=float)
    mod_durs = np.empty(n, dtype=float)
    convexities = np.empty(n, dtype=float)
    for i, sched in enumerate(schedules):
        res = price_bond(sched, float(yields[i]))
        clean_prices[i] = res.clean_price
        mod_durs[i] = res.modified_duration
        convexities[i] = res.convexity
    return clean_prices, mod_durs, convexities


def batch_exact_price_quantiles(
    schedules: list[CashFlowSchedule],
    yield_quantiles: np.ndarray,
) -> np.ndarray:
    """Compute exact clean price quantiles of shape (N, Q) from yield quantiles (N, Q)."""
    n, q = yield_quantiles.shape
    out = np.empty((n, q), dtype=float)
    for i, sched in enumerate(schedules):
        out[i] = exact_price_quantiles_from_yield_quantiles(sched, yield_quantiles[i])
    return out

