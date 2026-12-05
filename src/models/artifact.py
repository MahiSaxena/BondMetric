"""Persistence helpers for trained valuation models and market context bundles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from src.config import RESULTS_DIR, SEED, set_global_seed
from src.data import build_splits, generate_sample_dataset
from src.models.base import MarketContext
from src.models.spread_model import SpreadValuationModel

DEFAULT_BUNDLE_PATH: Path = RESULTS_DIR / "model_bundle.joblib"


def save_model_bundle(
    model: SpreadValuationModel,
    context: MarketContext,
    path: str | Path = DEFAULT_BUNDLE_PATH,
) -> Path:
    """Serialize trained valuation model and market context to disk."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "context": context}, p, compress=3)
    return p


def load_or_train_bundle(
    path: str | Path = DEFAULT_BUNDLE_PATH,
    seed: int = SEED,
) -> tuple[SpreadValuationModel, MarketContext]:
    """Load an existing model bundle or deterministically train one on sample data."""
    p = Path(path)
    if p.exists():
        payload: dict[str, Any] = joblib.load(p)
        return payload["model"], payload["context"]

    set_global_seed(seed)
    ds = generate_sample_dataset(seed=seed)
    splits = build_splits(ds.observations_df, seed=seed)
    ctx = MarketContext(curve_df=ds.curve_df, trades_df=ds.trades_df)
    model = SpreadValuationModel(seed=seed).fit(
        splits.train_df, cal_df=splits.cal_df, market_context=ctx
    )
    save_model_bundle(model, ctx, p)
    return model, ctx
