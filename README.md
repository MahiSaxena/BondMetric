# BondMetric — Illiquid Asset Valuation & Uncertainty Calibration

**Yubi Engineering Campus Challenge · Problem 2**

Prices non-actively-traded fixed-income instruments (unlisted NCDs, illiquid corporate bonds) and returns a
point price/yield **plus calibrated 50/80/90/95 % prediction intervals** and a confidence score.

## Run it (one command)

```bash
make run          # ~100 s on a laptop CPU, no GPU, no network. Budget is enforced at 180 s.
```

or, in a container:

```bash
docker build -t bondmetric . && docker run --rm bondmetric
```

No `make` (e.g. plain Windows)? Run the identical command directly:

```bash
pip install -r requirements.lock
python -m src.cli run-all
```

`make run` generates a synthetic market with a fixed seed (42), trains and calibrates the model, evaluates it on five
stress splits, runs the inline invariant checks, prints a metrics table, and writes everything to `results/`
(`metrics.json`, `eval_predictions.csv`, plots and `report.html`).

| Command | What it does |
|---|---|
| `make run` | Full end-to-end pipeline (default, < 3 min) |
| `make test` | 27 pytest unit, edge-case, adversarial and invariant tests (~20 s) |
| `make bench` | `make run` plus the 100k-row (10x) scale test (~2.5 min) |
| `make lint` | `ruff check` |
| `make docker-run` / `make docker-test` | Build the image, then run the pipeline / the tests inside it |

## Price your own instruments

```bash
python -m src.cli price --input instruments.csv --output priced.csv      # in: .csv/.parquet · out: .csv/.parquet/.json
python -m src.cli walkthrough                                            # unlisted BBB+ 4Y NCD, 60 days stale
uvicorn src.api.app:app --port 8000                                      # POST /price, GET /health, docs at /docs
```

### Input schema

Required columns: `instrument_id`, `valuation_date`, `maturity_date`, `coupon_rate` (0–1), `coupon_freq`
(0, 1, 2, 4, 12), `day_count` (`30/360` or `ACT/365`).

Optional (missing values are handled and flagged, never silently dropped): `issuer_id`, `issue_date`, `rating`
(AAA … BB), `sector`, `seniority`, `is_secured`, `issue_size_cr`, `is_amortizing`, `amortization_rate`, `face_value`,
`last_trade_price`, `last_trade_yield`, `last_trade_date`, `days_since_last_trade`, `benchmark_yield`.
Unseen ratings, sectors and issuers are accepted and widen the interval instead of failing.

### Output columns

`pred_spread_bps`, `pred_yield`, `pred_clean_price`, `modified_duration`, `convexity`,
`yield_lower/upper_{50,80,90,95}`, `price_lower/upper_{50,80,90,95}`, `confidence_score`, and the flags
`ood_flag`, `low_confidence_flag`, `staleness_flag`, `missing_data_flag`, plus `top_drivers` (TreeSHAP) and
`comparable_bonds` (nearest liquid comparables).

## Architecture

```mermaid
flowchart LR
    A[Instrument CSV / Parquet / API JSON] --> B[Schema validation<br/>src/data/schema.py]
    B --> C[Cash-flow schedule + day-count<br/>src/pricing/schedule.py]
    C --> D[Features: rating, tenor, duration,<br/>staleness, liquid comparables, curve state<br/>src/models/features.py]
    D --> E[LightGBM spread model<br/>monotone constraints<br/>src/models/spread_model.py]
    D --> F[Quantile dispersion models]
    E --> G[Locally adaptive CQR +<br/>OOD / staleness / regime multipliers<br/>src/models/uncertainty.py]
    F --> G
    G --> H[Online ACI alpha update]
    H --> I[Yield quantiles -> exact price quantiles<br/>src/pricing/bond_math.py]
    I --> J[Prices, intervals, confidence, flags,<br/>SHAP drivers, comparables]
    J --> K[CLI · FastAPI · HTML report]
```

**Key idea:** model the *spread over the benchmark curve* (not the price), calibrate intervals with conformalized
quantile regression for finite-sample coverage, widen them for stale / out-of-distribution / unseen-issuer
instruments, adapt online under regime shift (ACI), then map yield quantiles to prices through the exact pricing
function.

## Folder map

```
src/
  config.py          seeds, rating/sector enums, runtime budget (180 s)
  cli.py             price | walkthrough | run-all
  data/              NSS-curve market simulator, schema validation, leak-free splits
  pricing/           schedules, day-count, YTM solver (Newton + bisection), duration, convexity
  models/            baselines A/B, LightGBM spread model, CQR/ACI calibrator, features, model bundle
  bench/             metrics (Wilson, pinball, Winkler, ECE, bootstrap) and the benchmark pipeline
  api/               FastAPI service
  ui/                HTML report + walkthrough
tests/               27 tests: pricing, data, models, API/CLI, invariants, adversarial, anti-hardcoding
docs/                implementation plan
AI_LOG.md            AI assistance audit log (genuine bugs and fixes)
```

## Reproducibility

* Python 3.12; base image `python:3.12.8-slim`; every direct and transitive dependency pinned with `==`
  (`requirements.lock`; `requirements.txt` lists the direct ones).
* Global seed 42 and `PYTHONHASHSEED=42`; identical input gives identical output (tested, including row-order
  permutation invariance).
* No network access is needed at runtime. All sample data is generated on the fly.

## Invariants proved by the tests

Coverage lower bound (Wilson) on temporal, unseen-issuer and illiquid splits · nested, ordered, non-crossing
intervals · finite positive prices · price↔yield round trip to 1e-8 · pull-to-par · price monotone in yield ·
spread monotone in rating · wider intervals for stale / stressed / out-of-distribution inputs · determinism ·
no train/test leakage · manipulated last-trade resilience · fresh-market (different seed and parameters)
generalisation. See `tests/test_invariants.py`.

## Known limitations

Under a strong, unseen regime shift (calm → stress) the static intervals under-cover (63 % at nominal 90 %); ACI
recovers part of it (80 %) but not all. Data are synthetic, so absolute numbers say nothing about real Indian
credit markets. Details and the scale analysis are in `SUBMISSION.md`.
