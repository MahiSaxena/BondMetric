"""Synthetic market simulation, schema validation, data loading, and splits."""

from src.data.loader import generate_sample_dataset, load_instruments, save_outputs
from src.data.schema import (
    InstrumentInputRow,
    SchemaValidationError,
    validate_instruments_df,
)
from src.data.simulator import (
    MarketDataset,
    SimulatorConfig,
    nss_yield,
    simulate_market,
)
from src.data.splits import EvaluationSplits, assert_no_leakage, build_splits

__all__ = [
    "EvaluationSplits",
    "InstrumentInputRow",
    "MarketDataset",
    "SchemaValidationError",
    "SimulatorConfig",
    "assert_no_leakage",
    "build_splits",
    "generate_sample_dataset",
    "load_instruments",
    "nss_yield",
    "save_outputs",
    "simulate_market",
    "validate_instruments_df",
]
