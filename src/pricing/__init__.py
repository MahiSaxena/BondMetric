"""Fixed-income pricing core: cash-flow schedules, YTM solver, duration, and convexity."""

from src.pricing.bond_math import (
    BondPricingResult,
    batch_build_schedules,
    batch_exact_price_quantiles,
    batch_price_from_yields,
    clean_price_from_yield,
    delta_price_interval_from_yield,
    dirty_price_from_yield,
    duration_and_convexity,
    exact_price_quantiles_from_yield_quantiles,
    price_bond,
    yield_from_clean_price,
    yield_from_dirty_price,
)
from src.pricing.schedule import (
    CashFlowSchedule,
    adjust_business_day,
    build_cashflow_schedule,
    year_fraction,
)

__all__ = [
    "BondPricingResult",
    "CashFlowSchedule",
    "adjust_business_day",
    "batch_build_schedules",
    "batch_exact_price_quantiles",
    "batch_price_from_yields",
    "build_cashflow_schedule",
    "clean_price_from_yield",
    "delta_price_interval_from_yield",
    "dirty_price_from_yield",
    "duration_and_convexity",
    "exact_price_quantiles_from_yield_quantiles",
    "price_bond",
    "year_fraction",
    "yield_from_clean_price",
    "yield_from_dirty_price",
]
