"""FastAPI service exposing /health and batch /price endpoints."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import CONFIDENCE_LEVELS, SEED
from src.data.schema import InstrumentInputRow, SchemaValidationError
from src.models.artifact import DEFAULT_BUNDLE_PATH, load_or_train_bundle
from src.models.base import MarketContext
from src.models.spread_model import SpreadValuationModel

app = FastAPI(
    title="BondMetric — Illiquid Asset Valuation & Uncertainty Engine",
    version="0.1.0",
    description="Spread-over-benchmark fixed-income valuation with locally adaptive CQR/ACI uncertainty intervals.",
)


class PriceBatchRequest(BaseModel):
    """Validated batch valuation request."""

    instruments: list[InstrumentInputRow] = Field(default_factory=list)
    include_explanations: bool = Field(default=True)


class IntervalBounds(BaseModel):
    """Yield and clean-price prediction interval at one confidence level."""

    level: float
    yield_lower: float
    yield_upper: float
    price_lower: float
    price_upper: float


class ValuationPrediction(BaseModel):
    """Single-instrument valuation response with calibrated intervals and attributions."""

    instrument_id: str
    valuation_date: str
    benchmark_yield: float
    pred_spread_bps: float
    pred_yield: float
    pred_clean_price: float
    modified_duration: float
    convexity: float
    intervals: list[IntervalBounds]
    confidence_score: float
    ood_flag: bool
    low_confidence_flag: bool
    staleness_flag: bool
    missing_data_flag: bool
    top_drivers: list[dict[str, Any]]
    comparable_bonds: list[dict[str, Any]]


class PriceBatchResponse(BaseModel):
    """Batch valuation response."""

    count: int
    model: str
    predictions: list[ValuationPrediction]


@lru_cache(maxsize=1)
def get_model_bundle() -> tuple[SpreadValuationModel, MarketContext]:
    """Load and cache the trained model bundle for API serving."""
    bundle_path = Path(os.environ.get("BONDMETRIC_MODEL_PATH", str(DEFAULT_BUNDLE_PATH)))
    return load_or_train_bundle(path=bundle_path, seed=SEED)


def _format_predictions(
    pred_df: pd.DataFrame, include_explanations: bool
) -> list[ValuationPrediction]:
    results: list[ValuationPrediction] = []
    for i in range(len(pred_df)):
        row = pred_df.iloc[i]
        intervals = []
        for lvl in CONFIDENCE_LEVELS:
            pct = int(round(lvl * 100))
            intervals.append(
                IntervalBounds(
                    level=lvl,
                    yield_lower=round(float(row[f"yield_lower_{pct}"]), 6),
                    yield_upper=round(float(row[f"yield_upper_{pct}"]), 6),
                    price_lower=round(float(row[f"price_lower_{pct}"]), 4),
                    price_upper=round(float(row[f"price_upper_{pct}"]), 4),
                )
            )
        drivers_raw = str(row["top_drivers"]) if include_explanations else "[]"
        comps_raw = str(row["comparable_bonds"]) if include_explanations else "[]"
        try:
            drivers = json.loads(drivers_raw) if drivers_raw.startswith("[") else [{"driver": drivers_raw}]
        except json.JSONDecodeError:
            drivers = [{"driver": drivers_raw}]
        try:
            comps = json.loads(comps_raw) if comps_raw.startswith("[") else []
        except json.JSONDecodeError:
            comps = []

        results.append(
            ValuationPrediction(
                instrument_id=str(row["instrument_id"]),
                valuation_date=pd.Timestamp(row["valuation_date"]).strftime("%Y-%m-%d"),
                benchmark_yield=round(float(row["benchmark_yield"]), 6),
                pred_spread_bps=round(float(row["pred_spread_bps"]), 2),
                pred_yield=round(float(row["pred_yield"]), 6),
                pred_clean_price=round(float(row["pred_clean_price"]), 4),
                modified_duration=round(float(row["modified_duration"]), 4),
                convexity=round(float(row["convexity"]), 4),
                intervals=intervals,
                confidence_score=round(float(row["confidence_score"]), 4),
                ood_flag=bool(row["ood_flag"]),
                low_confidence_flag=bool(row["low_confidence_flag"]),
                staleness_flag=bool(row["staleness_flag"]),
                missing_data_flag=bool(row["missing_data_flag"]),
                top_drivers=drivers,
                comparable_bonds=comps,
            )
        )
    return results


@app.get("/health")
async def health() -> dict[str, Any]:
    """Service liveness and model status check."""
    return {"status": "ok", "model": "lgbm_spread_cqr", "seed": SEED}


@app.post("/price", response_model=PriceBatchResponse)
async def price_batch(req: PriceBatchRequest) -> PriceBatchResponse:
    """Price a batch of fixed-income instruments with 50/80/90/95% calibrated intervals."""
    if len(req.instruments) == 0:
        return PriceBatchResponse(count=0, model="lgbm_spread_cqr", predictions=[])

    records = [item.model_dump() for item in req.instruments]
    raw_df = pd.DataFrame(records)
    model, ctx = get_model_bundle()
    try:
        pred_df = model.predict_interval(
            raw_df,
            levels=CONFIDENCE_LEVELS,
            market_context=ctx,
            include_explanations=req.include_explanations,
        )
    except SchemaValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return PriceBatchResponse(
        count=len(pred_df),
        model=model.name,
        predictions=_format_predictions(pred_df, include_explanations=req.include_explanations),
    )
