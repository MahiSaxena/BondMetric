"""Synthetic fixed-income market simulator (NSS curve, issuers, regimes, sparse trades)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import (
    RATING_ORDER,
    RATING_TO_ORDINAL,
    SECTORS,
    SEED,
    SENIORITY_LEVELS,
)

DEFAULT_RATING_SPREADS_BPS: dict[str, float] = {
    "AAA": 45.0,
    "AA+": 65.0,
    "AA": 90.0,
    "AA-": 120.0,
    "A+": 160.0,
    "A": 210.0,
    "A-": 265.0,
    "BBB+": 330.0,
    "BBB": 410.0,
    "BBB-": 505.0,
    "BB+": 630.0,
    "BB": 780.0,
}

DEFAULT_SECTOR_SPREADS_BPS: dict[str, float] = {
    "Banking": -10.0,
    "Energy": 0.0,
    "Manufacturing": 10.0,
    "Telecom": 15.0,
    "Infra": 25.0,
    "NBFC": 35.0,
    "RealEstate": 65.0,
}


@dataclass
class SimulatorConfig:
    """Configurable market simulation parameters (supports fresh-market anti-hardcoding tests)."""

    seed: int = SEED
    n_days: int = 600
    n_issuers: int = 220
    bonds_per_issuer_max: int = 3
    obs_stride_days: int = 5
    start_date: str = "2023-01-02"

    # NSS benchmark curve baseline parameters (in decimal, e.g. 0.072 = 7.2%)
    nss_b0_mean: float = 0.0735
    nss_b1_mean: float = -0.0085
    nss_b2_mean: float = 0.0040
    nss_b3_mean: float = 0.0030
    nss_lam1: float = 1.8
    nss_lam2: float = 6.5

    # Credit spread parameters (bps)
    spread_scale: float = 1.0
    issuer_latent_std_bps: float = 22.0
    stress_start_frac: float = 0.78
    stress_spread_mult: float = 1.45
    stress_spread_add_bps: float = 35.0
    stress_vol_mult: float = 1.8
    outlier_print_prob: float = 0.02

    rating_spreads_bps: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_RATING_SPREADS_BPS)
    )
    sector_spreads_bps: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_SECTOR_SPREADS_BPS)
    )


@dataclass
class MarketDataset:
    """Container for simulated benchmark curves, issuer/bond static data, trade tape, and panels."""

    curve_df: pd.DataFrame
    bonds_df: pd.DataFrame
    trades_df: pd.DataFrame
    observations_df: pd.DataFrame
    config: SimulatorConfig


def nss_yield(
    tau: np.ndarray | float,
    b0: np.ndarray | float,
    b1: np.ndarray | float,
    b2: np.ndarray | float,
    b3: np.ndarray | float,
    lam1: float = 1.8,
    lam2: float = 6.5,
) -> np.ndarray | float:
    """Evaluate Nelson-Siegel-Svensson spot/benchmark yield for maturity tau (in years)."""
    t = np.maximum(np.asarray(tau, dtype=float), 1e-4)
    x1 = t / lam1
    x2 = t / lam2
    f1 = (1.0 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    f3 = (1.0 - np.exp(-x2)) / x2 - np.exp(-x2)
    y = b0 + b1 * f1 + b2 * f2 + b3 * f3
    if np.ndim(tau) == 0 and np.ndim(b0) == 0:
        return float(y)
    return y


def _simulate_nss_factors(
    dates: pd.DatetimeIndex, cfg: SimulatorConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """Simulate time-varying NSS benchmark curve factors over business days."""
    n = len(dates)
    b0 = np.empty(n, dtype=float)
    b1 = np.empty(n, dtype=float)
    b2 = np.empty(n, dtype=float)
    b3 = np.empty(n, dtype=float)

    b0[0] = cfg.nss_b0_mean
    b1[0] = cfg.nss_b1_mean
    b2[0] = cfg.nss_b2_mean
    b3[0] = cfg.nss_b3_mean

    stress_idx = int(cfg.stress_start_frac * n)
    regime = np.array(["calm"] * n, dtype=object)
    regime[stress_idx:] = "stress"

    for t in range(1, n):
        # In stress regime, flight-to-safety lowers short/long G-sec slightly with higher vol
        vol_mult = 1.5 if t >= stress_idx else 1.0
        target_b0 = cfg.nss_b0_mean - (0.0020 if t >= stress_idx else 0.0)
        b0[t] = 0.992 * b0[t - 1] + 0.008 * target_b0 + rng.normal(0.0, 0.00025 * vol_mult)
        b1[t] = 0.985 * b1[t - 1] + 0.015 * cfg.nss_b1_mean + rng.normal(0.0, 0.00035 * vol_mult)
        b2[t] = 0.985 * b2[t - 1] + 0.015 * cfg.nss_b2_mean + rng.normal(0.0, 0.00030 * vol_mult)
        b3[t] = 0.985 * b3[t - 1] + 0.015 * cfg.nss_b3_mean + rng.normal(0.0, 0.00025 * vol_mult)

    curve_df = pd.DataFrame(
        {
            "date": dates,
            "b0": b0,
            "b1": b1,
            "b2": b2,
            "b3": b3,
            "lam1": cfg.nss_lam1,
            "lam2": cfg.nss_lam2,
            "regime": regime,
        }
    )
    curve_df["bench_2y"] = nss_yield(2.0, b0, b1, b2, b3, cfg.nss_lam1, cfg.nss_lam2)
    curve_df["bench_5y"] = nss_yield(5.0, b0, b1, b2, b3, cfg.nss_lam1, cfg.nss_lam2)
    curve_df["bench_10y"] = nss_yield(10.0, b0, b1, b2, b3, cfg.nss_lam1, cfg.nss_lam2)
    curve_df["curve_slope_10_2"] = curve_df["bench_10y"] - curve_df["bench_2y"]
    curve_df["curve_curvature"] = (
        2.0 * curve_df["bench_5y"] - curve_df["bench_2y"] - curve_df["bench_10y"]
    )
    return curve_df


def _simulate_universe(
    dates: pd.DatetimeIndex,
    curve_df: pd.DataFrame,
    cfg: SimulatorConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Generate synthetic corporate issuers and fixed-income bonds."""
    rating_probs = np.array([0.12, 0.13, 0.14, 0.12, 0.11, 0.10, 0.09, 0.07, 0.05, 0.03, 0.02, 0.02])
    rating_probs /= rating_probs.sum()

    sector_probs = np.array([0.22, 0.16, 0.14, 0.12, 0.16, 0.08, 0.12])
    sector_probs /= sector_probs.sum()

    start_dt = dates[0]
    rows: list[dict] = []
    bond_counter = 0

    for i in range(cfg.n_issuers):
        issuer_id = f"ISS_{i:04d}"
        sector = str(rng.choice(SECTORS, p=sector_probs))
        rating = str(rng.choice(RATING_ORDER, p=rating_probs))
        latent_bps = float(rng.normal(0.0, cfg.issuer_latent_std_bps))

        # Issuer-level liquidity propensity (0 = very illiquid, 1 = liquid)
        r_ord = RATING_TO_ORDINAL[rating]
        base_liq = np.clip(0.85 - 0.065 * r_ord + rng.normal(0.0, 0.15), 0.05, 0.95)
        n_bonds = int(rng.integers(1, cfg.bonds_per_issuer_max + 1))

        for _ in range(n_bonds):
            bond_counter += 1
            instr_id = f"BOND_{bond_counter:05d}"
            # Issue dates before or early in the simulation window
            issue_offset_days = int(rng.integers(-720, 120))
            issue_date = start_dt + pd.Timedelta(days=issue_offset_days)
            orig_tenor_years = float(rng.choice([2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 12.0]))
            maturity_date = issue_date + pd.Timedelta(days=int(round(orig_tenor_years * 365.25)))
            # Ensure bonds remain active through much of the window
            if maturity_date < dates[int(len(dates) * 0.35)]:
                maturity_date = dates[int(len(dates) * 0.45)] + pd.Timedelta(
                    days=int(rng.integers(180, 1800))
                )

            freq = int(rng.choice([0, 1, 2, 4], p=[0.08, 0.42, 0.38, 0.12]))
            day_count = str(rng.choice(["ACT/365", "30/360"], p=[0.60, 0.40]))
            seniority = str(rng.choice(SENIORITY_LEVELS, p=[0.48, 0.38, 0.14]))
            is_secured = seniority == "Senior Secured"
            is_amortizing = bool(rng.random() < 0.10)
            amort_rate = float(rng.uniform(0.05, 0.15)) if is_amortizing else 0.0

            size_mu = 6.2 - 0.18 * r_ord
            issue_size_cr = float(np.clip(np.exp(rng.normal(size_mu, 0.85)), 25.0, 8000.0))

            # Coupon anchored near initial fair yield (0 if zero-coupon)
            if freq == 0:
                coupon_rate = 0.0
            else:
                init_bench = float(
                    nss_yield(
                        max(0.5, orig_tenor_years),
                        curve_df["b0"].iloc[0],
                        curve_df["b1"].iloc[0],
                        curve_df["b2"].iloc[0],
                        curve_df["b3"].iloc[0],
                        cfg.nss_lam1,
                        cfg.nss_lam2,
                    )
                )
                approx_spread = (
                    cfg.rating_spreads_bps[rating] * cfg.spread_scale
                    + cfg.sector_spreads_bps[sector]
                    + latent_bps
                ) / 10000.0
                coupon_rate = float(
                    np.round(np.clip(init_bench + approx_spread + rng.normal(0.0, 0.003), 0.04, 0.18), 4)
                )

            bond_liq = float(
                np.clip(
                    0.55 * base_liq
                    + 0.30 * np.clip((np.log(issue_size_cr) - 3.2) / 5.5, 0.0, 1.0)
                    + rng.normal(0.0, 0.08),
                    0.02,
                    0.96,
                )
            )
            liq_tier = "liquid" if bond_liq >= 0.55 else ("semi_liquid" if bond_liq >= 0.28 else "illiquid")

            rows.append(
                {
                    "instrument_id": instr_id,
                    "issuer_id": issuer_id,
                    "sector": sector,
                    "rating": rating,
                    "rating_ordinal": r_ord,
                    "seniority": seniority,
                    "is_secured": is_secured,
                    "coupon_rate": coupon_rate,
                    "coupon_freq": freq,
                    "day_count": day_count,
                    "face_value": 100.0,
                    "issue_date": issue_date,
                    "maturity_date": maturity_date,
                    "issue_size_cr": round(issue_size_cr, 2),
                    "is_amortizing": is_amortizing,
                    "amortization_rate": round(amort_rate, 4),
                    "issuer_latent_bps": latent_bps,
                    "liquidity_score": bond_liq,
                    "liquidity_tier": liq_tier,
                }
            )

    return pd.DataFrame(rows)


def simulate_market(cfg: SimulatorConfig | None = None) -> MarketDataset:
    """Simulate a multi-year fixed-income market with benchmark curves, spreads, and sparse trades."""
    cfg = cfg or SimulatorConfig()
    rng = np.random.default_rng(cfg.seed)

    dates = pd.bdate_range(start=cfg.start_date, periods=cfg.n_days)
    curve_df = _simulate_nss_factors(dates, cfg, rng)
    bonds_df = _simulate_universe(dates, curve_df, cfg, rng)

    n_days = len(dates)
    n_bonds = len(bonds_df)

    # Pre-extract static bond arrays for vectorized simulation across (n_days, n_bonds)
    date_ns = dates.asi8[:, None]  # (D, 1)
    mat_ns = pd.DatetimeIndex(bonds_df["maturity_date"]).asi8[None, :]  # (1, B)
    iss_ns = pd.DatetimeIndex(bonds_df["issue_date"]).asi8[None, :]  # (1, B)

    ns_per_year = 365.25 * 86400.0 * 1e9
    tenor_years = (mat_ns - date_ns) / ns_per_year  # (D, B)
    active_mask = (date_ns >= iss_ns) & (tenor_years > 0.04)  # active & > ~15 days to maturity

    # Benchmark yield for every (day, bond)
    tau_clipped = np.clip(tenor_years, 0.05, 30.0)
    b0 = curve_df["b0"].to_numpy()[:, None]
    b1 = curve_df["b1"].to_numpy()[:, None]
    b2 = curve_df["b2"].to_numpy()[:, None]
    b3 = curve_df["b3"].to_numpy()[:, None]
    bench_yield = nss_yield(tau_clipped, b0, b1, b2, b3, cfg.nss_lam1, cfg.nss_lam2)

    # Static spread components (bps)
    rating_base = (
        bonds_df["rating"].map(cfg.rating_spreads_bps).to_numpy(dtype=float) * cfg.spread_scale
    )[None, :]
    sector_base = bonds_df["sector"].map(cfg.sector_spreads_bps).to_numpy(dtype=float)[None, :]
    seniority_map = {"Senior Secured": -15.0, "Senior Unsecured": 0.0, "Subordinated": 45.0}
    seniority_adj = bonds_df["seniority"].map(seniority_map).to_numpy(dtype=float)[None, :]
    issuer_latent = bonds_df["issuer_latent_bps"].to_numpy(dtype=float)[None, :]
    liq_score = bonds_df["liquidity_score"].to_numpy(dtype=float)[None, :]
    liq_premium = (1.0 - liq_score) * 75.0 * cfg.spread_scale
    amort_adj = np.where(bonds_df["is_amortizing"].to_numpy(), 12.0, 0.0)[None, :]

    # Time-varying regime multiplier & sector shock
    is_stress = (curve_df["regime"] == "stress").to_numpy()[:, None]
    r_ord = bonds_df["rating_ordinal"].to_numpy(dtype=float)[None, :]

    # Common market spread factor + sector-specific AR(1) shocks
    mkt_factor = np.zeros((n_days, 1), dtype=float)
    for t in range(1, n_days):
        vol = 3.5 * (cfg.stress_vol_mult if is_stress[t, 0] else 1.0)
        mkt_factor[t, 0] = 0.96 * mkt_factor[t - 1, 0] + rng.normal(0.0, vol)

    # Idiosyncratic AR(1) spread residual per bond (heteroskedastic: noisier for illiquid/lower-rated)
    idio = np.zeros((n_days, n_bonds), dtype=float)
    idio_scale = (6.0 + 18.0 * (1.0 - liq_score) + 1.8 * r_ord) * cfg.spread_scale
    for t in range(1, n_days):
        vm = cfg.stress_vol_mult if is_stress[t, 0] else 1.0
        idio[t, :] = 0.90 * idio[t - 1, :] + rng.normal(0.0, idio_scale[0] * 0.35 * vm)

    regime_mult = np.where(is_stress, cfg.stress_spread_mult + 0.025 * r_ord, 1.0)
    regime_add = np.where(is_stress, cfg.stress_spread_add_bps, 0.0)
    tenor_term = 9.0 * np.log1p(tau_clipped)

    true_spread_bps = (
        rating_base * regime_mult
        + regime_add
        + sector_base * np.where(is_stress, 1.35, 1.0)
        + seniority_adj
        + issuer_latent * np.where(is_stress, 1.25, 1.0)
        + liq_premium * np.where(is_stress, 1.4, 1.0)
        + amort_adj
        + tenor_term
        + mkt_factor
        + idio
    )
    true_spread_bps = np.maximum(true_spread_bps, 5.0)
    true_yield = np.maximum(0.005, bench_yield + true_spread_bps / 10000.0)

    # Daily sparse trade arrivals
    base_trade_prob = 0.004 + 0.42 * (liq_score ** 2.1)
    trade_prob = np.where(is_stress, base_trade_prob * 0.55, base_trade_prob)
    trade_prob = np.where(active_mask, trade_prob, 0.0)
    trade_occurred = rng.random((n_days, n_bonds)) < trade_prob

    # Trade print noise (bid-ask half spread + microstructure noise + occasional outlier print)
    half_ba_bps = (3.0 + 28.0 * (1.0 - liq_score)) * np.where(is_stress, 1.8, 1.0)
    ba_sign = rng.choice([-1.0, 1.0], size=(n_days, n_bonds))
    micro_noise_bps = rng.normal(0.0, (4.0 + 14.0 * (1.0 - liq_score)) * np.where(is_stress, 1.5, 1.0))
    is_outlier = (rng.random((n_days, n_bonds)) < cfg.outlier_print_prob) & (liq_score < 0.5)
    outlier_shock_bps = np.where(is_outlier, rng.choice([-1.0, 1.0], size=(n_days, n_bonds)) * rng.uniform(60.0, 160.0, size=(n_days, n_bonds)), 0.0)

    trade_spread_bps = np.maximum(5.0, true_spread_bps + ba_sign * half_ba_bps + micro_noise_bps + outlier_shock_bps)
    trade_yield = np.maximum(0.005, bench_yield + trade_spread_bps / 10000.0)

    # Build sparse trades_df
    t_day_idx, t_bond_idx = np.where(trade_occurred)
    trades_df = pd.DataFrame(
        {
            "trade_date": dates[t_day_idx],
            "instrument_id": bonds_df["instrument_id"].to_numpy()[t_bond_idx],
            "issuer_id": bonds_df["issuer_id"].to_numpy()[t_bond_idx],
            "rating": bonds_df["rating"].to_numpy()[t_bond_idx],
            "sector": bonds_df["sector"].to_numpy()[t_bond_idx],
            "liquidity_tier": bonds_df["liquidity_tier"].to_numpy()[t_bond_idx],
            "tenor_years": np.round(tenor_years[t_day_idx, t_bond_idx], 4),
            "benchmark_yield": bench_yield[t_day_idx, t_bond_idx],
            "trade_yield": trade_yield[t_day_idx, t_bond_idx],
            "trade_spread_bps": trade_spread_bps[t_day_idx, t_bond_idx],
            "is_outlier_print": is_outlier[t_day_idx, t_bond_idx],
        }
    )

    # Track strictly past last trade (s < t) forward across days without lookahead
    last_trade_day_idx = np.full(n_bonds, -1, dtype=int)
    last_trade_yld = np.full(n_bonds, np.nan, dtype=float)
    last_trade_spr = np.full(n_bonds, np.nan, dtype=float)

    sample_days = set(range(20, n_days, cfg.obs_stride_days))
    # Also include final stress days densely enough for calibration/evaluation
    obs_records: list[pd.DataFrame] = []

    date_arr = dates.to_numpy()

    for t in range(n_days):
        if t in sample_days:
            act = active_mask[t]
            b_idx = np.where(act)[0]
            if len(b_idx) > 0:
                ltd_idx = last_trade_day_idx[b_idx]
                has_prev = ltd_idx >= 0
                days_since = np.where(
                    has_prev,
                    (dates[t] - dates[np.maximum(ltd_idx, 0)]).days.astype(float),
                    np.nan,
                )
                ltd_dates = np.where(has_prev, date_arr[np.maximum(ltd_idx, 0)], np.datetime64("NaT"))

                sub = bonds_df.iloc[b_idx].copy()
                sub["valuation_date"] = dates[t]
                sub["regime"] = curve_df["regime"].iloc[t]
                sub["tenor_years"] = tenor_years[t, b_idx]
                sub["benchmark_yield"] = bench_yield[t, b_idx]
                sub["true_spread_bps"] = true_spread_bps[t, b_idx]
                sub["true_yield"] = true_yield[t, b_idx]
                sub["last_trade_date"] = pd.to_datetime(ltd_dates)
                sub["last_trade_yield"] = last_trade_yld[b_idx]
                sub["last_trade_spread_bps"] = last_trade_spr[b_idx]
                sub["days_since_last_trade"] = days_since
                sub["missing_last_trade_flag"] = ~has_prev
                sub["missing_rating_flag"] = False
                sub["unseen_sector_flag"] = False
                obs_records.append(sub)

        # Update last trade AFTER recording day t's observation (strict s < t causality!)
        traded_t = np.where(trade_occurred[t])[0]
        if len(traded_t) > 0:
            last_trade_day_idx[traded_t] = t
            last_trade_yld[traded_t] = trade_yield[t, traded_t]
            last_trade_spr[traded_t] = trade_spread_bps[t, traded_t]

    observations_df = pd.concat(obs_records, ignore_index=True)
    observations_df = observations_df.sort_values(
        ["valuation_date", "instrument_id"], kind="mergesort"
    ).reset_index(drop=True)

    return MarketDataset(
        curve_df=curve_df,
        bonds_df=bonds_df,
        trades_df=trades_df.sort_values(["trade_date", "instrument_id"], kind="mergesort").reset_index(drop=True),
        observations_df=observations_df,
        config=cfg,
    )
