# AI Assistance Audit Log

This file records every genuine instance during development where AI-generated code, assumptions, or designs contained a flaw, subtle bug, or wrong assumption, along with the diagnosis and fix. Entries are logged chronologically as encountered; nothing is fabricated.

---

### Entry 1 — LightGBM `monotone_constraints` incompatible with `objective="quantile"` (Phase 3)
- **Context**: In `src/models/spread_model.py`, both the point estimator (`alpha=0.50`) and dispersion quantile models initially used `lightgbm.LGBMRegressor(objective="quantile", monotone_constraints=...)`.
- **Failure**: Running `pytest tests/test_models.py` failed with `lightgbm.basic.LightGBMError: Cannot use monotone_constraints in quantile objective, please disable it` (LightGBM 4.5.0 C API forbids monotonic leaf constraints with quantile/pinball loss).
- **Diagnosis**: AI assumed LightGBM supports `monotone_constraints` across all regression objectives, whereas LightGBM restricts `monotone_constraints` to gradient-compatible objectives (`regression`, `huber`, etc.) and rejects `quantile` because quantile leaf values are order statistics rather than gradient-step means.
- **Fix**: Switched `point_model` to `objective="huber"` (`alpha=50.0`) with `monotone_constraints=POINT_MONOTONE` (preserving both outlier robustness and strict `rating_ordinal` / `comp_mean_spread_bps` monotonicity + TreeSHAP attributions), while running `disp_models` with `objective="quantile"` (without `monotone_constraints`) solely to extract conditional dispersion half-widths around `q_0.50` for downstream CQR calibration.

### Entry 2 — Huber loss `alpha=50.0` severely underfit high-yield (`BB`) credit spreads (Phase 3)
- **Context**: In `src/models/spread_model.py`, `point_model` used `objective="huber"` with `alpha=50.0`, `learning_rate=0.05`, and `n_estimators=120`.
- **Failure**: `tests/test_models.py::test_models_fit_predict_and_beat_baselines` failed with `temporal: model MAE 29.7 bps > Baseline B 23.0 bps`. Per-rating diagnostics showed `BB` bonds had mean true spread `868.9 bps` vs. model prediction `577.2 bps` (`~292 bps` bias).
- **Diagnosis**: With `alpha=50.0` on target spreads spanning `45–880 bps`, Huber loss saturated gradients at `±50` for every residual exceeding 50 bps, capping cumulative boosting movement to `120 * 0.05 * 50 = 300 bps` from the ~260 bps sample mean.
- **Fix**: Switched `point_model` to `objective="regression"` (exact L2 gradient/Newton steps with `monotone_constraints=POINT_MONOTONE`) while keeping outlier resilience in `features.py` (`dampened_last_spread_bps`), and set `sector_id` as a non-negative categorical feature.

### Entry 3 — Seen-issuer `cal_df` under-estimated conformal quantiles for unseen issuers (Phase 3)
- **Context**: `SpreadValuationModel` calibrated CQR conformity scores solely on `cal_df`, which shared issuers with `train_df`.
- **Failure**: On `tests/test_models.py`, `cal_df` achieved `MAE = 18.1 bps` (`90.4%` coverage) and `temporal` achieved `93.3%` coverage, whereas `unseen_issuer` had `MAE = 27.6 bps` and dropped to `85.2%` coverage (`< 86%`).
- **Diagnosis**: Tree splits on static bond attributes (`coupon_rate`, `log_issue_size`, `sector_id`, `rating_ordinal`) partially memorized training issuers' latent credit factors (`issuer_latent_std_bps`), making `cal_df` residuals smaller than true out-of-issuer residuals and violating exchangeability for `unseen_issuer`.
- **Fix**: Added (1) `GroupKFold(issuer_id)` out-of-issuer cross-fitted residual scores combined with `cal_df` temporal scores during calibration, and (2) `seen_issuers` tracking in `ConformalCalibrator` to apply an epistemic OOD multiplier when pricing an unseen issuer.

### Entry 4 — Pooling seen-issuer and out-of-issuer conformal scores inflated seen-issuer ECE (Phase 5)
- **Context**: Entry 3 pooled `GroupKFold` out-of-issuer residuals directly into `cal_df` conformal score pools.
- **Failure**: `tests/test_invariants.py` failed ECE bounds (`temporal` ECE `0.0819`, fresh market ECE `0.0920`) because `temporal` over-covered (`cov_50=0.615`, `cov_90=0.971`) even though `unseen_issuer` had `ECE=0.0297`.
- **Diagnosis**: Mixing wider out-of-issuer errors into the global conformal pool inflated `q_hat` for seen issuers, pushing seen-issuer 50%/80%/90% empirical coverage well above nominal levels.
- **Fix**: Calibrated `score_pools` cleanly on `cal_df` alone (matching seen-issuer exchangeability), and used the `GroupKFold` vs. `cal_df` residual ratio to learn an adaptive `unseen_issuer_scale` multiplier applied selectively when `issuer_id` is unseen.

### Entry 5 — I.I.D. conformal quantile correction under-covered under panel autocorrelation (Phase 5)
- **Context**: `ConformalCalibrator.fit_calibration` applied the standard i.i.d. finite-sample conformal index `(1 - alpha) * (n_cal + 1) / n_cal`.
- **Failure**: `tests/test_invariants.py::test_coverage_invariant_and_calibration_metrics` failed on `temporal` (`cov_90 = 0.8706`, `binom_pval = 0.0002`) because daily observations across bonds share common AR(1) market-factor correlation and mild temporal drift beyond `cal_df`.
- **Diagnosis**: Treating correlated panel rows in `cal_df` as `n_cal ~ 1000` independent draws gave a near-zero finite-sample margin (`0.9009`), ignoring effective sample size `n_eff << n_cal` under panel dependence.
- **Fix**: Replaced `n_cal` in the conformal quantile finite-sample factor with a panel-effective sample size `n_eff = max(25.0, n_cal / 12.0)` (capped at `q_level <= 1.0`) and used the full `cal_df` window (`recent_window_frac = 1.0`), restoring `>= 90%` temporal coverage while preserving low ECE.
