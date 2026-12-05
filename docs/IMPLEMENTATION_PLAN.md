# Implementation Plan — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

## 1. Repository Layout
Target root (`BondMetric/`, matching the required submission schema):
- `README.md` — One-command run (`make run` / `docker run`), Mermaid architecture diagram, input schema, folder map, benchmark reproduction.
- `SUBMISSION.md` — Strictly `<= 800` words across the 8 mandated sections.
- `Dockerfile` — Pinned `python:3.11.9-slim`, pinned `requirements.txt`, non-root user, offline runtime.
- `Makefile` — Targets: `run`, `test`, `bench`, `build`, `docker-run`, `lint`.
- `requirements.txt` — Exact `==` pinned versions for all runtime, test, and lint dependencies.
- `AI_LOG.md` — Chronological log of real bugs/flaws encountered and fixed.
- `docs/` — Minimal scratch/design notes (`IMPLEMENTATION_PLAN.md`).
- `src/` — Modular Python package (`config.py`, `data/`, `pricing/`, `models/`, `api/`, `ui/`, `bench/`, `cli.py`).
- `tests/` — Pytest suite (unit, invariant, edge-case, adversarial, anti-hardcoding).

## 2. Module Breakdown & Data Flow

### Data Flow
1. **Market Simulation / Ingestion (`src/data/`)**:
   - Benchmark Nelson-Siegel-Svensson (NSS) G-sec curve over ~750 trading days (~3 years).
   - ~300 issuers across sectors and ratings (`AAA`..`BB`), with latent issuer credit factors, seniority, secured flag, day-count (`30/360`, `ACT/365`), amortizing/bullet structures, and issue size.
   - Regime-switching spread process (calm vs. stress regime) + liquidity-driven sparse trade prints with bid-ask noise and stale prints.
   - Strict schema validation (`schema.py`) for external CSV/Parquet with graceful handling of missing optional fields.
   - Leak-free evaluation splits (`splits.py`): Temporal, Unseen-Issuer, Regime-Shift (calm train -> stress test), and Extreme-Illiquidity.
2. **Pricing Core (`src/pricing/`)**:
   - `schedule.py`: Deterministic cash-flow dates, business-day adjustments, `30/360` & `ACT/365` year fractions, accrued interest, zero-coupon & amortizing support.
   - `bond_math.py`: Clean <-> dirty price, Newton-Raphson + bisection YTM solver (`< 1e-8` round-trip error), modified duration, convexity, and exact monotone yield-quantile -> clean-price-quantile transformation.
3. **Models & Uncertainty Calibration (`src/models/`)**:
   - Common interface (`BaseValuationModel`): `fit`, `predict_point`, `predict_interval`.
   - **Baseline A**: Last-traded price/spread with staleness decay.
   - **Baseline B**: Matrix pricing (`rating x tenor_bucket x sector` median spread over benchmark with hierarchical fallback).
   - **Main Model**: LightGBM predicting **spread over benchmark** (`bps`) with monotonic constraints (worse rating -> non-decreasing spread), using leak-free features: instrument terms, days since last trade, last-trade spread, kNN liquid comparable spreads/dispersion, and curve/regime state.
   - **Uncertainty Layer**:
     - Multi-quantile LightGBM (`[0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975]`) + isotonic/sort non-crossing repair.
     - Locally Adaptive Conformalized Quantile Regression (CQR) normalized by a liquidity/staleness/difficulty scale `sigma_hat(x)` so illiquid & OOD assets receive wider intervals.
     - Time-aware rolling calibration + Adaptive Conformal Inference (ACI) online `alpha_t` updates for regime shifts.
     - Distance-based OOD detection & confidence score in `[0, 1]` with low-confidence flags and interval widening.
4. **CLI, FastAPI & Reporting UI (`src/cli.py`, `src/api/`, `src/ui/`)**:
   - `python -m src.cli price --input X --output Y` (outputs point price/yield, 50/80/90/95% intervals, confidence, flags, top drivers / liquid comps).
   - FastAPI `/health` and batch `/price` endpoints with Pydantic validation.
   - Static self-contained HTML report (`results/report.html`) generated during `make run` (interval fan, comparable bonds, calibration diagram, coverage-by-segment chart, plus the unlisted BBB+ 4-year NCD 60-day stale walkthrough), plus optional Streamlit viewer.
5. **Benchmarks (`src/bench/`)**:
   - Accuracy (price & yield MAE/RMSE vs Baselines A & B across all splits and liquidity buckets).
   - Calibration (PICP, mean width, Winkler score, pinball loss, ECE, regime shift with vs. without ACI).
   - Paired statistical tests & bootstrap CIs; runtime/latency/throughput at 1, 1k, 10k, 100k rows; memory & 10x bottleneck analysis saved to `results/metrics.json` + plots.

## 3. Planned Test Suite (`tests/`)
- Coverage invariant (90% nominal coverage >= 90% minus Wilson/binomial tolerance on temporal, unseen-issuer, and illiquid splits).
- Interval nesting (`50 <= 80 <= 90 <= 95`), `lower <= point <= upper`, non-crossing quantiles.
- Positivity & finiteness; price-yield round-trip within `1e-8`; pull-to-par convergence.
- Price-yield monotonicity & rating-spread monotonicity.
- Uncertainty monotonicity (stale > liquid comp; stress > calm; OOD > in-dist).
- Byte-identical determinism & row-permutation invariance.
- Calibration metrics (pinball loss, Winkler score, ECE) bounded.
- Edge cases (zero-coupon, bullet vs amortizing, near-maturity, matured, missing last-trade/rating, unseen sector/issuer, negative/extreme yields, duplicates, single-row, empty batch, schema errors).
- Adversarial & leakage tests (outlier/manipulated last print, covariate shift, zero test-period/issuer leakage into fit/calibration).
- Anti-hardcoding test (fresh market seed & parameter ranges).
