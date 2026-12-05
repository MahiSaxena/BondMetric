"""Input schema validation for instrument CSV/Parquet files and API batches."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config import DAY_COUNT_CONVENTIONS, RATING_ORDER, SECTORS, SENIORITY_LEVELS


class SchemaValidationError(ValueError):
    """Raised when user-supplied instrument data violates the documented schema."""


REQUIRED_COLUMNS: tuple[str, ...] = (
    "instrument_id",
    "valuation_date",
    "maturity_date",
    "coupon_rate",
    "coupon_freq",
    "day_count",
)

OPTIONAL_DEFAULTS: dict[str, Any] = {
    "issuer_id": "UNKNOWN_ISSUER",
    "rating": "MISSING",
    "sector": "UNKNOWN",
    "seniority": "Senior Unsecured",
    "is_secured": False,
    "issue_size_cr": np.nan,
    "is_amortizing": False,
    "amortization_rate": 0.0,
    "face_value": 100.0,
    "last_trade_price": np.nan,
    "last_trade_yield": np.nan,
    "last_trade_date": pd.NaT,
    "days_since_last_trade": np.nan,
    "benchmark_yield": np.nan,
    "issue_date": pd.NaT,
}


class InstrumentInputRow(BaseModel):
    """Validated schema for a single fixed-income valuation request."""

    model_config = ConfigDict(extra="allow", str_strip_whitespace=True)

    instrument_id: str = Field(..., min_length=1)
    issuer_id: str = Field(default="UNKNOWN_ISSUER")
    valuation_date: date
    maturity_date: date
    issue_date: date | None = None
    coupon_rate: float = Field(..., ge=0.0, le=1.0)
    coupon_freq: int = Field(...)
    day_count: str = Field(default="30/360")
    face_value: float = Field(default=100.0, gt=0.0)
    rating: str | None = Field(default="MISSING")
    sector: str | None = Field(default="UNKNOWN")
    seniority: str | None = Field(default="Senior Unsecured")
    is_secured: bool = Field(default=False)
    issue_size_cr: float | None = Field(default=None, gt=0.0)
    is_amortizing: bool = Field(default=False)
    amortization_rate: float = Field(default=0.0, ge=0.0, lt=1.0)
    last_trade_price: float | None = Field(default=None, gt=0.0)
    last_trade_yield: float | None = Field(default=None, ge=-0.20, le=1.50)
    last_trade_date: date | None = None
    days_since_last_trade: float | None = Field(default=None, ge=0.0)
    benchmark_yield: float | None = Field(default=None, ge=-0.10, le=0.50)

    @field_validator("coupon_freq")
    @classmethod
    def _validate_freq(cls, v: int) -> int:
        if v not in (0, 1, 2, 4, 12):
            raise ValueError(f"coupon_freq must be one of 0, 1, 2, 4, 12; got {v}")
        return v

    @field_validator("day_count")
    @classmethod
    def _validate_day_count(cls, v: str) -> str:
        norm = v.strip().upper().replace("ACT/365F", "ACT/365")
        if norm not in DAY_COUNT_CONVENTIONS:
            raise ValueError(
                f"day_count must be one of {DAY_COUNT_CONVENTIONS}; got '{v}'"
            )
        return norm

    @field_validator("rating", mode="before")
    @classmethod
    def _normalize_rating(cls, v: Any) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
            return "MISSING"
        s = str(v).strip().upper()
        return s if s in RATING_ORDER else "UNSEEN_" + s

    @field_validator("sector", mode="before")
    @classmethod
    def _normalize_sector(cls, v: Any) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
            return "UNKNOWN"
        s = str(v).strip()
        return s if s in SECTORS else "UNSEEN_" + s

    @field_validator("seniority", mode="before")
    @classmethod
    def _normalize_seniority(cls, v: Any) -> str:
        if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
            return "Senior Unsecured"
        s = str(v).strip()
        if s in SENIORITY_LEVELS:
            return s
        return "Senior Unsecured"


def validate_instruments_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize an instruments DataFrame, handling missing optional fields.

    Args:
        df: Raw DataFrame loaded from CSV/Parquet or constructed in memory.

    Returns:
        Normalized DataFrame with canonical types and explicit missingness defaults.

    Raises:
        SchemaValidationError: If required columns are missing or values are invalid.
    """
    if not isinstance(df, pd.DataFrame):
        raise SchemaValidationError("Input must be a pandas DataFrame.")

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise SchemaValidationError(
            f"Missing required columns: {missing_cols}. "
            f"Required columns are: {list(REQUIRED_COLUMNS)}"
        )

    out = df.copy()
    if len(out) == 0:
        for col, default in OPTIONAL_DEFAULTS.items():
            if col not in out.columns:
                out[col] = pd.Series(dtype="object" if isinstance(default, str) else "float64")
        return out

    # Fill missing optional columns cleanly
    for col, default in OPTIONAL_DEFAULTS.items():
        if col not in out.columns:
            out[col] = default

    # Validate instrument_id
    if out["instrument_id"].isna().any() or (out["instrument_id"].astype(str).str.strip() == "").any():
        raise SchemaValidationError("Column 'instrument_id' contains empty or null values.")
    out["instrument_id"] = out["instrument_id"].astype(str).str.strip()

    # Parse dates strictly
    for dcol in ("valuation_date", "maturity_date"):
        parsed = pd.to_datetime(out[dcol], errors="coerce")
        if parsed.isna().any():
            bad_idx = out.index[parsed.isna()].tolist()[:5]
            raise SchemaValidationError(
                f"Column '{dcol}' has unparseable or missing dates at rows {bad_idx}."
            )
        out[dcol] = parsed

    for opt_dcol in ("last_trade_date", "issue_date"):
        out[opt_dcol] = pd.to_datetime(out[opt_dcol], errors="coerce")

    # Numeric required checks
    out["coupon_rate"] = pd.to_numeric(out["coupon_rate"], errors="coerce")
    if out["coupon_rate"].isna().any() or (out["coupon_rate"] < 0).any() or (out["coupon_rate"] > 1.0).any():
        raise SchemaValidationError(
            "Column 'coupon_rate' must be finite decimal rates in [0.0, 1.0] (e.g., 0.085 for 8.5%)."
        )

    freq_num = pd.to_numeric(out["coupon_freq"], errors="coerce")
    if freq_num.isna().any() or (~freq_num.isin([0, 1, 2, 4, 12])).any():
        raise SchemaValidationError("Column 'coupon_freq' must contain values in {0, 1, 2, 4, 12}.")
    out["coupon_freq"] = freq_num.astype(int)

    # Day count normalization
    out["day_count"] = (
        out["day_count"]
        .astype(str)
        .str.strip()
        .str.upper()
        .str.replace("ACT/365F", "ACT/365", regex=False)
    )
    bad_dc = ~out["day_count"].isin(DAY_COUNT_CONVENTIONS)
    if bad_dc.any():
        bad_vals = out.loc[bad_dc, "day_count"].unique().tolist()
        raise SchemaValidationError(
            f"Unsupported day_count values {bad_vals}; expected one of {DAY_COUNT_CONVENTIONS}."
        )

    # Optional numerics
    for ncol in ("face_value", "issue_size_cr", "last_trade_price", "last_trade_yield", "days_since_last_trade", "benchmark_yield", "amortization_rate"):
        out[ncol] = pd.to_numeric(out[ncol], errors="coerce")

    out["face_value"] = out["face_value"].fillna(100.0)
    if (out["face_value"] <= 0).any():
        raise SchemaValidationError("Column 'face_value' must be strictly positive.")

    if (out["issue_size_cr"].dropna() <= 0).any():
        raise SchemaValidationError("Column 'issue_size_cr' must be positive when provided.")
    if (out["last_trade_price"].dropna() <= 0).any():
        raise SchemaValidationError("Column 'last_trade_price' must be positive when provided.")
    if ((out["last_trade_yield"].dropna() < -0.20) | (out["last_trade_yield"].dropna() > 1.50)).any():
        raise SchemaValidationError("Column 'last_trade_yield' out of valid range [-0.20, 1.50].")
    if ((out["amortization_rate"].fillna(0.0) < 0.0) | (out["amortization_rate"].fillna(0.0) >= 1.0)).any():
        raise SchemaValidationError("Column 'amortization_rate' must be in [0.0, 1.0).")

    # Normalize categorical missingness cleanly without raising on unseen categories
    out["issuer_id"] = out["issuer_id"].fillna("UNKNOWN_ISSUER").astype(str).str.strip()
    out.loc[out["issuer_id"] == "", "issuer_id"] = "UNKNOWN_ISSUER"

    out["rating"] = out["rating"].fillna("MISSING").astype(str).str.strip().str.upper()
    out.loc[out["rating"].isin(["", "NAN", "NONE"]), "rating"] = "MISSING"

    out["sector"] = out["sector"].fillna("UNKNOWN").astype(str).str.strip()
    out.loc[out["sector"].isin(["", "nan", "None", "NAN", "NONE"]), "sector"] = "UNKNOWN"

    out["seniority"] = out["seniority"].fillna("Senior Unsecured").astype(str).str.strip()
    out.loc[~out["seniority"].isin(SENIORITY_LEVELS), "seniority"] = "Senior Unsecured"

    out["is_secured"] = out["is_secured"].map(lambda x: bool(x) if pd.notna(x) else False).astype(bool)
    out["is_amortizing"] = out["is_amortizing"].map(lambda x: bool(x) if pd.notna(x) else False).astype(bool)
    out["amortization_rate"] = out["amortization_rate"].fillna(0.0)

    # Derive days_since_last_trade if last_trade_date is given and days_since_last_trade is missing
    has_ltd = out["last_trade_date"].notna() & out["days_since_last_trade"].isna()
    if has_ltd.any():
        delta = (out.loc[has_ltd, "valuation_date"] - out.loc[has_ltd, "last_trade_date"]).dt.days
        out.loc[has_ltd, "days_since_last_trade"] = delta.clip(lower=0).astype(float)

    # Flag missing optional fields explicitly for downstream OOD/confidence logic
    out["missing_rating_flag"] = out["rating"].isin(["MISSING"]) | (~out["rating"].isin(RATING_ORDER))
    out["missing_last_trade_flag"] = out["last_trade_price"].isna() & out["last_trade_yield"].isna()
    out["unseen_sector_flag"] = ~out["sector"].isin(SECTORS)

    return out
