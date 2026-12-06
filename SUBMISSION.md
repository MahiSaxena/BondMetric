# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** MAHI SAXENA
**Institution & Roll Identifier:** VIT BHOPAL UNIVERSITY | 23BAI11267
**GitHub Repository Link:** https://github.com/MahiSaxena/BondMetric

## 1. Problem Definition
Unlisted bonds and NCDs trade rarely, so last prints are stale and noisy. The engine must price any such instrument and attach statistically valid prediction intervals (50/80/90/95%) and a confidence score, generalising to unseen issuers, extreme illiquidity and regime changes.

## 2. Solution Approach with Use Case
1. User supplies a CSV/Parquet (or API JSON); six fields are required, the rest optional.
2. Schema validation normalises inputs and flags missing data.
3. Engine builds the cash-flow schedule, benchmark yield and liquid comparables.
4. Output: spread, yield, price, four nested intervals, confidence, flags, SHAP drivers, comparables.

Use case: an unlisted BBB+ 4-year NBFC NCD, 60 days since last trade → yield 10.84%, clean price 98.72, 90% price interval [94.56, 101.71], stale flag, confidence 0.58.

**Trade-offs:** modelling spread (not price) removes curve moves from the target. Conformal calibration beats Bayesian/GP models on distribution-free coverage and cost.

## 3. User Interface Design
CLI (`price`, `walkthrough`, `run-all`), FastAPI `/price` and `/health`, and a static `results/report.html` (price fans, reliability diagram, segment coverage).

## 4. System Architecture & Technical Approach
**Formulation:** yield = benchmark(t, T) + s, with s = f(x) + ε. LightGBM (L2) predicts s, with monotone constraints on rating and comparable mean spread. Features: rating, tenor, duration, coupon, sector, seniority, size, staleness, dampened last-trade spread, kNN liquid-comparable spread, curve level/slope.

**Uncertainty:** quantile models give local half-widths; conformalized quantile regression gives P(y ∈ C) ≥ 1−α under exchangeability. Multipliers widen intervals for staleness, stress and out-of-distribution inputs; unseen issuers get a scale learned from GroupKFold out-of-issuer residuals. Adaptive conformal inference, αₜ₊₁ = αₜ + γ(α − errₜ), restores coverage under drift. Yield quantiles map to prices through the exact monotone pricing function.

**Pricing:** Newton YTM solver with bisection fallback, 30/360 and ACT/365, duration, convexity.

## 5. Invariants, Concurrency & Edge Conditions
**Guaranteed:** lower ≤ point ≤ upper; nested non-crossing intervals; finite positive prices; price↔yield round trip within 1e-8; pull-to-par; price falls as yield rises; spread rises as rating worsens; stale, stressed and OOD inputs never get narrower intervals; deterministic, row-order-invariant output; no train/test leakage.

**Tested (27 tests):** zero-coupon, amortizing, matured bonds, missing rating/last trade, unseen sector/issuer, extreme yields, duplicates, empty batches, schema violations, a manipulated last print, covariate shift, and a fresh market with another seed (anti-hardcoding). Coverage uses Wilson lower bounds.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** 1 vCPU x86-64, Python 3.12.3, LightGBM 4.5.0, seed 42; synthetic market (NSS curve, 180 issuers, 352 bonds, 29,471 observations, stress from 78% of timeline).

| Split | MAE bps: main / last-trade / matrix | 90% coverage | ECE |
|---|---|---|---|
| Temporal | 17.9 / 29.8 / 26.7 | 91.4% (Wilson LB 90.6%) | 0.027 |
| Unseen issuer | 24.1 / 24.3 / 39.9 | 95.8% | 0.037 |
| Illiquid | 24.6 / 51.3 / 33.0 | 96.6% | 0.083 |
| Regime shift, static | 135.8 / 98.2 / 189.0 | 63.0% | 0.237 |
| Regime shift, ACI | 135.8 / 98.2 / 189.0 | 80.0% | 0.124 |

Paired tests: the main model beats both baselines on temporal and illiquid splits (p < 1e-20), ties last-trade on unseen issuers (p = 0.40), and loses to it under regime shift.

**Performance:** latency p50/p95/p99 = 155/175/209 ms per instrument; 1,206 instr/s at 1k rows, 1,987 at 10k; training 19 s; `make run` ≈ 100 s.

## 7. Trade-Off Analysis & Scalability Limits
**Trade-offs:** conformal intervals over-cover on illiquid and unseen splits in exchange for guaranteed coverage; multipliers are hand-designed, not learned.

**Limits:** under an unseen regime shift, coverage fails (63% static, 80% with ACI) and point accuracy degrades. Remedy: regime-conditional recalibration and rolling calibration windows.

**10x bottleneck (100k rows, `make bench`):** 40.5 s at 2,469 instr/s; 25.5 s (63%) is Python/pandas feature and schedule construction, 15.0 s is model plus CQR. Remedy: vectorised or Numba schedules cached per bond, sharded workers, precomputed comparable indexes, an in-memory model server.

## 8. AI Assistance Audit Log
**Tools:** Antigravity agent (code, planning), Claude (prompt design, packaging).

**Flaw 1:** AI assumed LightGBM permits monotone constraints with a quantile objective; it raises `LightGBMError`. Fix: an L2 point model carries constraints; quantile models only estimate dispersion.

**Flaw 2:** Huber loss (alpha=50) capped boosting near 300 bps, underpredicting BB spreads by ~290 bps. Fix: L2.

**Flaw 3:** calibrating on seen issuers under-covered unseen ones (85.2%); pooling out-of-issuer residuals over-covered seen ones (ECE 0.08). Fix: calibrate on `cal_df` alone plus a learned unseen-issuer multiplier.

**Flaw 4:** the default run included a 100k-row stage (148 s of 180 s). Fix: opt-in `--full-scale`.
