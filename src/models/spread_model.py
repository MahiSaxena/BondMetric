"""Main spread-space LightGBM + Locally Adaptive CQR/ACI valuation model."""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.config import CONFIDENCE_LEVELS, QUANTILE_ALPHAS, SEED
from src.models.base import BaseValuationModel, MarketContext
from src.models.features import FEATURE_COLUMNS, build_feature_matrix
from src.models.uncertainty import ConformalCalibrator, assemble_prediction_dataframe
from src.pricing.bond_math import batch_price_from_yields

# Fundamental + comparable features for base dispersion quantiles (excludes staleness/OOD
# so monotonic difficulty scaling in ConformalCalibrator never gets jittered by tree splits)
BASE_DISPERSION_COLS: list[str] = [
    "rating_ordinal",
    "rating_missing",
    "tenor_years",
    "log_tenor",
    "approx_duration",
    "coupon_rate",
    "coupon_freq",
    "is_zero_coupon",
    "is_amortizing",
    "is_secured",
    "seniority_ord",
    "sector_id",
    "sector_unseen",
    "log_issue_size",
    "issue_size_missing",
    "comp_mean_spread_bps",
    "comp_std_spread_bps",
    "bench_yield",
    "bench_level_5y",
    "curve_slope_10_2",
    "curve_curvature",
    "mkt_ig_spread_idx_bps",
    "mkt_hy_spread_idx_bps",
]

# Monotone constraints: +1 for rating_ordinal (worse rating -> non-decreasing spread)
# and +1 for comp_mean_spread_bps (higher comp spread -> non-decreasing spread).
POINT_MONOTONE: list[int] = [
    1 if c in ("rating_ordinal", "comp_mean_spread_bps") else 0 for c in FEATURE_COLUMNS
]


class SpreadValuationModel(BaseValuationModel):
    """LightGBM spread-over-benchmark model with monotonic constraints and adaptive CQR/ACI."""

    name = "lgbm_spread_cqr"

    def __init__(
        self,
        seed: int = SEED,
        n_estimators: int = 240,
        learning_rate: float = 0.06,
        num_leaves: int = 31,
        aci_gamma: float = 0.05,
    ) -> None:
        self.seed = seed
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.point_model: lgb.LGBMRegressor | None = None
        self.disp_models: dict[float, lgb.LGBMRegressor] = {}
        self.calibrator = ConformalCalibrator(aci_gamma=aci_gamma)

    def _make_point_lgbm(self) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(
            objective="regression",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=20,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.5,
            reg_lambda=1.5,
            monotone_constraints=POINT_MONOTONE,
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
        )

    def _make_quantile_lgbm(self, alpha: float) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=self.seed,
            n_jobs=1,  # Deterministic single-thread tree fitting
            verbose=-1,
        )

    def fit(
        self,
        train_df: pd.DataFrame,
        cal_df: pd.DataFrame | None = None,
        market_context: MarketContext | None = None,
    ) -> "SpreadValuationModel":
        """Fit spread point/quantile models on train_df and calibrate CQR on cal_df."""
        _, x_tr, _, _ = build_feature_matrix(
            train_df, context=market_context, include_explanations=False
        )
        y_tr = train_df["true_spread_bps"].to_numpy(dtype=float)

        # Point model = L2 regression with monotonic rating/comp constraints
        self.point_model = self._make_point_lgbm()
        self.point_model.fit(x_tr[FEATURE_COLUMNS], y_tr, categorical_feature=["sector_id"])

        # Base dispersion quantile ensemble on fundamental+comp features
        x_tr_disp = x_tr[BASE_DISPERSION_COLS]
        self.disp_models.clear()
        for q in QUANTILE_ALPHAS:
            mdl = self._make_quantile_lgbm(q)
            mdl.fit(x_tr_disp, y_tr, categorical_feature=["sector_id"])
            self.disp_models[q] = mdl

        self.calibrator.fit_ood_reference(x_tr, issuer_ids=train_df["issuer_id"])

        # Out-of-issuer cross-fitted scores capture unseen-issuer epistemic dispersion
        extra_scores_by_level: dict[float, np.ndarray] = {}
        unique_issuers = train_df["issuer_id"].nunique()
        if unique_issuers >= 4 and len(train_df) >= 200:
            n_splits = min(4, unique_issuers)
            gkf = GroupKFold(n_splits=n_splits)
            oof_pt = np.empty(len(train_df), dtype=float)
            x_full = x_tr[FEATURE_COLUMNS]
            for tr_idx, va_idx in gkf.split(x_full, y_tr, groups=train_df["issuer_id"]):
                fold_mdl = self._make_point_lgbm()
                fold_mdl.fit(
                    x_full.iloc[tr_idx],
                    y_tr[tr_idx],
                    categorical_feature=["sector_id"],
                )
                oof_pt[va_idx] = fold_mdl.predict(x_full.iloc[va_idx])

            # Subsample recent half of OOF train points so temporal recency isn't diluted
            oof_tail = max(0, int(len(train_df) * 0.5))
            x_oof = x_tr.iloc[oof_tail:]
            y_oof = y_tr[oof_tail:]
            pt_oof = oof_pt[oof_tail:]
            h_lo_oof, h_hi_oof = self._predict_base_half_widths(x_oof)
            _, m_st_o, m_rg_o, m_od_o = self.calibrator.compute_ood_and_multipliers(x_oof)
            m_oof = m_st_o * m_rg_o * m_od_o
            ref_lvl = 0.90 if 0.90 in h_lo_oof else CONFIDENCE_LEVELS[-1]
            sig_oof = np.maximum(5.0, 0.5 * (h_lo_oof[ref_lvl] + h_hi_oof[ref_lvl]))
            for lvl in CONFIDENCE_LEVELS:
                q_lo_o = pt_oof - m_oof * np.maximum(2.0, h_lo_oof[lvl])
                q_hi_o = pt_oof + m_oof * np.maximum(2.0, h_hi_oof[lvl])
                extra_scores_by_level[lvl] = (
                    np.maximum(q_lo_o - y_oof, y_oof - q_hi_o) / (m_oof * sig_oof)
                )

        # Calibrate CQR on held-out leak-free cal_df (or fallback to tail of train_df if none)
        if cal_df is not None and len(cal_df) > 0:
            _, x_cal, _, _ = build_feature_matrix(
                cal_df, context=market_context, include_explanations=False
            )
            y_cal = cal_df["true_spread_bps"].to_numpy(dtype=float)
            cal_dates = cal_df["valuation_date"]
            cal_issuers = cal_df["issuer_id"]
        else:
            split_idx = max(1, int(len(train_df) * 0.8))
            x_cal = x_tr.iloc[split_idx:].reset_index(drop=True)
            y_cal = y_tr[split_idx:]
            cal_dates = train_df["valuation_date"].iloc[split_idx:]
            cal_issuers = train_df["issuer_id"].iloc[split_idx:]

        pt_cal = self.point_model.predict(x_cal[FEATURE_COLUMNS])
        h_lo, h_hi = self._predict_base_half_widths(x_cal)
        self.calibrator.fit_calibration(
            y_true_spread=y_cal,
            point_spread=pt_cal,
            half_lo_by_level=h_lo,
            half_hi_by_level=h_hi,
            x_cal=x_cal,
            cal_dates=cal_dates,
            issuer_ids=cal_issuers,
            extra_scores_by_level=extra_scores_by_level or None,
        )
        return self

    def _predict_base_half_widths(
        self, x_df: pd.DataFrame
    ) -> tuple[dict[float, np.ndarray], dict[float, np.ndarray]]:
        """Predict sorted non-crossing fundamental spread half-widths around median."""
        x_disp = x_df[BASE_DISPERSION_COLS]
        q_cols = [self.disp_models[q].predict(x_disp) for q in QUANTILE_ALPHAS]
        q_mat = np.sort(np.column_stack(q_cols), axis=1)  # Enforce exact non-crossing
        # Index 4 corresponds to alpha=0.50 in QUANTILE_ALPHAS
        q_med = q_mat[:, 4]

        level_to_pair = {
            0.95: (0, 8),
            0.90: (1, 7),
            0.80: (2, 6),
            0.50: (3, 5),
        }
        half_lo: dict[float, np.ndarray] = {}
        half_hi: dict[float, np.ndarray] = {}
        for lvl, (i_lo, i_hi) in level_to_pair.items():
            half_lo[lvl] = np.maximum(2.0, q_med - q_mat[:, i_lo])
            half_hi[lvl] = np.maximum(2.0, q_mat[:, i_hi] - q_med)
        return half_lo, half_hi

    def _compute_top_drivers(self, x_feat: pd.DataFrame) -> list[str]:
        """Compute exact TreeSHAP top-3 spread drivers per row."""
        assert self.point_model is not None
        contribs = self.point_model.predict(x_feat, pred_contrib=True)
        # Last column is bias term
        shap_vals = contribs[:, :-1]
        drivers: list[str] = []
        for i in range(len(x_feat)):
            row_shap = shap_vals[i]
            top_idx = np.argsort(np.abs(row_shap))[::-1][:3]
            items = [
                {
                    "feature": FEATURE_COLUMNS[int(j)],
                    "shap_bps": round(float(row_shap[int(j)]), 1),
                    "value": round(float(x_feat.iloc[i, int(j)]), 4),
                }
                for j in top_idx
            ]
            drivers.append(json.dumps(items))
        return drivers

    def predict_point(
        self, df: pd.DataFrame, market_context: MarketContext | None = None
    ) -> pd.DataFrame:
        if self.point_model is None:
            raise RuntimeError("Model must be fit before calling predict_point.")
        norm_df, x_df, schedules, _ = build_feature_matrix(
            df, context=market_context, include_explanations=False
        )
        if len(norm_df) == 0:
            return pd.DataFrame(
                columns=["instrument_id", "valuation_date", "pred_spread_bps", "pred_yield", "pred_clean_price"]
            )
        pred_spr = np.maximum(self.point_model.predict(x_df[FEATURE_COLUMNS]), -150.0)
        bench = x_df["bench_yield"].to_numpy(dtype=float)
        pred_yield = np.maximum(bench + pred_spr / 10000.0, -0.05)
        prices, _, _ = batch_price_from_yields(schedules, pred_yield)
        return pd.DataFrame(
            {
                "instrument_id": norm_df["instrument_id"].to_numpy(),
                "valuation_date": pd.to_datetime(norm_df["valuation_date"]).to_numpy(),
                "pred_spread_bps": pred_spr,
                "pred_yield": pred_yield,
                "pred_clean_price": prices,
            }
        )

    def predict_interval(
        self,
        df: pd.DataFrame,
        levels: tuple[float, ...] = CONFIDENCE_LEVELS,
        market_context: MarketContext | None = None,
        online_aci: bool = False,
        include_explanations: bool = True,
    ) -> pd.DataFrame:
        if self.point_model is None:
            raise RuntimeError("Model must be fit before calling predict_interval.")
        norm_df, x_df, schedules, comp_summaries = build_feature_matrix(
            df, context=market_context, include_explanations=include_explanations
        )
        if len(norm_df) == 0:
            return self.empty_prediction_frame(levels)

        x_feat = x_df[FEATURE_COLUMNS]
        point_spread = np.maximum(self.point_model.predict(x_feat), -150.0)
        half_lo, half_hi = self._predict_base_half_widths(x_df)

        y_true_spread = (
            norm_df["true_spread_bps"].to_numpy(dtype=float)
            if "true_spread_bps" in norm_df.columns
            else None
        )

        lowers, uppers, confidence, ood_score = self.calibrator.apply(
            point_spread=point_spread,
            half_lo_by_level=half_lo,
            half_hi_by_level=half_hi,
            x_df=x_df,
            val_dates=norm_df["valuation_date"],
            y_true_spread=y_true_spread,
            online_aci=online_aci,
            issuer_ids=norm_df["issuer_id"],
        )

        drivers = self._compute_top_drivers(x_feat) if include_explanations else None

        return assemble_prediction_dataframe(
            norm_df=norm_df,
            x_df=x_df,
            schedules=schedules,
            comp_summaries=comp_summaries,
            point_spread_bps=point_spread,
            spread_lowers=lowers,
            spread_uppers=uppers,
            confidence_score=confidence,
            ood_score=ood_score,
            levels=levels,
            top_drivers=drivers,
        )
