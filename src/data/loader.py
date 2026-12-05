"""CSV/Parquet input/output utilities and fast sample market generation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import SEED
from src.data.schema import SchemaValidationError, validate_instruments_df
from src.data.simulator import MarketDataset, SimulatorConfig, simulate_market


def load_instruments(path: str | Path) -> pd.DataFrame:
    """Load and validate an arbitrary instrument CSV or Parquet file.

    Args:
        path: Path to `.csv` or `.parquet` file.

    Returns:
        Validated and normalized DataFrame ready for feature engineering and pricing.

    Raises:
        FileNotFoundError: If `path` does not exist.
        SchemaValidationError: If file format or schema validation fails.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".csv":
        raw_df = pd.read_csv(p)
    elif suffix in (".parquet", ".pq"):
        raw_df = pd.read_parquet(p)
    else:
        raise SchemaValidationError(
            f"Unsupported input format '{suffix}'. Expected .csv or .parquet."
        )

    return validate_instruments_df(raw_df)


def save_outputs(df: pd.DataFrame, path: str | Path) -> Path:
    """Save valuation predictions to CSV, Parquet, or JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    suffix = p.suffix.lower()
    if suffix == ".csv":
        df.to_csv(p, index=False)
    elif suffix in (".parquet", ".pq"):
        df.to_parquet(p, index=False)
    elif suffix == ".json":
        df.to_json(p, orient="records", indent=2, date_format="iso")
    else:
        raise ValueError(f"Unsupported output format '{suffix}'. Expected .csv, .parquet, or .json.")
    return p


def generate_sample_dataset(
    seed: int = SEED,
    n_days: int = 520,
    n_issuers: int = 180,
    obs_stride_days: int = 5,
) -> MarketDataset:
    """Generate a compact, realistic synthetic market dataset for fast end-to-end execution."""
    cfg = SimulatorConfig(
        seed=seed,
        n_days=n_days,
        n_issuers=n_issuers,
        obs_stride_days=obs_stride_days,
    )
    return simulate_market(cfg)
