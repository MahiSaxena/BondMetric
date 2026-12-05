"""Global configuration, deterministic seed utilities, and runtime budget tracking."""

from __future__ import annotations

import logging
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SEED: int = 42
MAX_RUNTIME_SECONDS: float = 180.0

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
RESULTS_DIR: Path = PROJECT_ROOT / "results"

RATING_ORDER: list[str] = [
    "AAA",
    "AA+",
    "AA",
    "AA-",
    "A+",
    "A",
    "A-",
    "BBB+",
    "BBB",
    "BBB-",
    "BB+",
    "BB",
]
RATING_TO_ORDINAL: dict[str, int] = {r: idx for idx, r in enumerate(RATING_ORDER)}

SECTORS: list[str] = [
    "NBFC",
    "Banking",
    "Infra",
    "Energy",
    "Manufacturing",
    "Telecom",
    "RealEstate",
]

SENIORITY_LEVELS: list[str] = [
    "Senior Secured",
    "Senior Unsecured",
    "Subordinated",
]
SENIORITY_TO_ORDINAL: dict[str, int] = {s: idx for idx, s in enumerate(SENIORITY_LEVELS)}

DAY_COUNT_CONVENTIONS: tuple[str, ...] = ("30/360", "ACT/365")
CONFIDENCE_LEVELS: tuple[float, ...] = (0.50, 0.80, 0.90, 0.95)
QUANTILE_ALPHAS: tuple[float, ...] = (
    0.025,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.975,
)


def set_global_seed(seed: int = SEED) -> None:
    """Fix Python and NumPy RNG seeds for deterministic execution."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure structured module logging."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger("bondmetric")


@dataclass
class RuntimeBudget:
    """Tracks elapsed wall-clock time against the challenge runtime limit."""

    max_seconds: float = MAX_RUNTIME_SECONDS
    start_time: float = field(default_factory=time.perf_counter)

    @property
    def elapsed(self) -> float:
        """Return elapsed seconds since start."""
        return time.perf_counter() - self.start_time

    @property
    def remaining(self) -> float:
        """Return remaining seconds within the budget."""
        return max(0.0, self.max_seconds - self.elapsed)

    def check(self, stage: str) -> float:
        """Verify elapsed time is within budget; raise TimeoutError if exceeded."""
        dt = self.elapsed
        if dt > self.max_seconds:
            raise TimeoutError(
                f"Runtime budget exceeded at stage '{stage}': {dt:.2f}s > {self.max_seconds:.2f}s"
            )
        return dt
