"""Self-contained static HTML valuation & calibration report (zero external runtime deps)."""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CONFIDENCE_LEVELS, RESULTS_DIR
from src.models.base import MarketContext
from src.models.spread_model import SpreadValuationModel


def build_walkthrough_case(
    model: SpreadValuationModel,
    context: MarketContext,
    valuation_date: str | pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Price an unlisted BBB+ 4-year NCD that has not traded in 60 days and sweep staleness fan."""
    if valuation_date is None:
        val_dt = pd.Timestamp(context.curve_df["date"].iloc[int(len(context.curve_df) * 0.72)])
    else:
        val_dt = pd.Timestamp(valuation_date)
    mat_dt = val_dt + pd.Timedelta(days=int(4 * 365.25))
    last_trade_dt = val_dt - pd.Timedelta(days=60)

    case_row = pd.DataFrame(
        [
            {
                "instrument_id": "NCD_UNLISTED_BBB+_4Y",
                "issuer_id": "UNLISTED_NBFC_CORP",
                "valuation_date": val_dt,
                "maturity_date": mat_dt,
                "coupon_rate": 0.1045,
                "coupon_freq": 2,
                "day_count": "ACT/365",
                "face_value": 100.0,
                "rating": "BBB+",
                "sector": "NBFC",
                "seniority": "Senior Secured",
                "is_secured": True,
                "issue_size_cr": 150.0,
                "is_amortizing": False,
                "last_trade_yield": 0.1060,
                "last_trade_date": last_trade_dt,
                "days_since_last_trade": 60.0,
            }
        ]
    )
    pred = model.predict_interval(
        case_row, levels=CONFIDENCE_LEVELS, market_context=context, include_explanations=True
    ).iloc[0]

    # Sweep staleness 1..120 days to render the price interval "fan"
    sweep_days = [1, 7, 15, 30, 45, 60, 90, 120]
    sweep_rows = []
    for d in sweep_days:
        r = case_row.copy()
        r["days_since_last_trade"] = float(d)
        r["last_trade_date"] = val_dt - pd.Timedelta(days=d)
        sweep_rows.append(r)
    sweep_df = pd.concat(sweep_rows, ignore_index=True)
    fan_df = model.predict_interval(
        sweep_df, levels=CONFIDENCE_LEVELS, market_context=context, include_explanations=False
    )

    try:
        comps = json.loads(str(pred["comparable_bonds"]))
    except json.JSONDecodeError:
        comps = []
    try:
        drivers = json.loads(str(pred["top_drivers"]))
    except json.JSONDecodeError:
        drivers = []

    return {
        "instrument_id": str(pred["instrument_id"]),
        "valuation_date": val_dt.strftime("%Y-%m-%d"),
        "maturity_date": mat_dt.strftime("%Y-%m-%d"),
        "rating": "BBB+",
        "sector": "NBFC",
        "tenor_years": 4.0,
        "days_since_last_trade": 60,
        "benchmark_yield": float(pred["benchmark_yield"]),
        "pred_spread_bps": float(pred["pred_spread_bps"]),
        "pred_yield": float(pred["pred_yield"]),
        "pred_clean_price": float(pred["pred_clean_price"]),
        "modified_duration": float(pred["modified_duration"]),
        "confidence_score": float(pred["confidence_score"]),
        "flags": {
            "ood_flag": bool(pred["ood_flag"]),
            "low_confidence_flag": bool(pred["low_confidence_flag"]),
            "staleness_flag": bool(pred["staleness_flag"]),
            "missing_data_flag": bool(pred["missing_data_flag"]),
        },
        "intervals": {
            str(int(lvl * 100)): {
                "yield_lower": float(pred[f"yield_lower_{int(lvl * 100)}"]),
                "yield_upper": float(pred[f"yield_upper_{int(lvl * 100)}"]),
                "price_lower": float(pred[f"price_lower_{int(lvl * 100)}"]),
                "price_upper": float(pred[f"price_upper_{int(lvl * 100)}"]),
            }
            for lvl in CONFIDENCE_LEVELS
        },
        "comparable_bonds": comps,
        "top_drivers": drivers,
        "fan_sweep": {
            "days": sweep_days,
            "point": fan_df["pred_clean_price"].round(4).tolist(),
            "lo_50": fan_df["price_lower_50"].round(4).tolist(),
            "hi_50": fan_df["price_upper_50"].round(4).tolist(),
            "lo_80": fan_df["price_lower_80"].round(4).tolist(),
            "hi_80": fan_df["price_upper_80"].round(4).tolist(),
            "lo_90": fan_df["price_lower_90"].round(4).tolist(),
            "hi_90": fan_df["price_upper_90"].round(4).tolist(),
            "lo_95": fan_df["price_lower_95"].round(4).tolist(),
            "hi_95": fan_df["price_upper_95"].round(4).tolist(),
        },
    }


def _fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_fan_chart_b64(fan: dict[str, Any]) -> str:
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    days = np.array(fan["days"], dtype=float)
    ax.fill_between(days, fan["lo_95"], fan["hi_95"], color="#93c5fd", alpha=0.35, label="95% CI")
    ax.fill_between(days, fan["lo_90"], fan["hi_90"], color="#60a5fa", alpha=0.40, label="90% CI")
    ax.fill_between(days, fan["lo_80"], fan["hi_80"], color="#3b82f6", alpha=0.45, label="80% CI")
    ax.fill_between(days, fan["lo_50"], fan["hi_50"], color="#1d4ed8", alpha=0.50, label="50% CI")
    ax.plot(days, fan["point"], color="#0f172a", linewidth=2.2, marker="o", label="Point Clean Price")
    ax.axvline(60, color="#dc2626", linestyle="--", linewidth=1.2, label="Walkthrough (60d stale)")
    ax.set_title("Clean Price Interval Fan vs. Trade Staleness (BBB+ 4Y NCD)")
    ax.set_xlabel("Days Since Last Trade")
    ax.set_ylabel("Clean Price (per 100 face)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    return _fig_to_base64(fig)


def _make_reliability_chart_b64(calibration_summary: dict[str, Any]) -> str:
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    nominal = [0.50, 0.80, 0.90, 0.95]
    ax.plot([0.45, 0.98], [0.45, 0.98], "k--", linewidth=1.2, label="Ideal Calibration")
    for split_name, vals in calibration_summary.items():
        emp = [vals.get(f"cov_{int(n * 100)}", np.nan) for n in nominal]
        ax.plot(nominal, emp, marker="o", linewidth=2.0, label=split_name)
    ax.set_title("Reliability / Coverage Diagram")
    ax.set_xlabel("Nominal Coverage")
    ax.set_ylabel("Empirical Coverage (PICP)")
    ax.set_xlim(0.45, 0.98)
    ax.set_ylim(0.40, 1.00)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    return _fig_to_base64(fig)


def _make_segment_chart_b64(segment_coverage: dict[str, float]) -> str:
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    labels = list(segment_coverage.keys())
    vals = [segment_coverage[k] * 100.0 for k in labels]
    colors = ["#2563eb" if v >= 87.0 else "#f59e0b" for v in vals]
    bars = ax.bar(range(len(labels)), vals, color=colors, alpha=0.88)
    ax.axhline(90.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Nominal 90% Target")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Empirical 90% Coverage (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Nominal 90% Interval Coverage by Generalization Segment")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    return _fig_to_base64(fig)


def generate_html_report(
    walkthrough: dict[str, Any],
    metrics: dict[str, Any],
    output_path: str | Path = RESULTS_DIR / "report.html",
) -> Path:
    """Write a self-contained static HTML dashboard with interactive form and benchmark charts."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fan_b64 = _make_fan_chart_b64(walkthrough["fan_sweep"])
    cal_summary = metrics.get("reliability_diagram", {})
    rel_b64 = _make_reliability_chart_b64(cal_summary)
    seg_cov = metrics.get("segment_cov90", {})
    seg_b64 = _make_segment_chart_b64(seg_cov)

    comp_rows_html = "".join(
        f"<tr><td>{html.escape(str(c.get('instrument_id', '')))}</td>"
        f"<td>{c.get('spread_bps', 0.0):.1f} bps</td>"
        f"<td>{c.get('distance', 0.0):.3f}</td></tr>"
        for c in walkthrough.get("comparable_bonds", [])
    )
    driver_rows_html = "".join(
        f"<tr><td>{html.escape(str(d.get('feature', '')))}</td>"
        f"<td>{d.get('shap_bps', 0.0):+.1f} bps</td>"
        f"<td>{d.get('value', 0.0)}</td></tr>"
        for d in walkthrough.get("top_drivers", [])
    )

    interval_rows_html = "".join(
        f"<tr><td>{lvl}%</td>"
        f"<td>[{vals['price_lower']:.3f}, {vals['price_upper']:.3f}]</td>"
        f"<td>[{vals['yield_lower']*100:.2f}%, {vals['yield_upper']*100:.2f}%]</td></tr>"
        for lvl, vals in walkthrough["intervals"].items()
    )

    split_rows_html = ""
    for split_name, split_data in metrics.get("splits", {}).items():
        m = split_data.get("lgbm_spread_cqr", {})
        ba = split_data.get("baseline_a_last_trade", {})
        bb = split_data.get("baseline_b_matrix_pricing", {})
        split_rows_html += (
            f"<tr><td>{html.escape(split_name)}</td>"
            f"<td>{m.get('yield_mae_bps', 0):.1f}</td>"
            f"<td>{ba.get('yield_mae_bps', 0):.1f}</td>"
            f"<td>{bb.get('yield_mae_bps', 0):.1f}</td>"
            f"<td>{m.get('price_mae', 0):.3f}</td>"
            f"<td>{m.get('cov_90', 0)*100:.1f}%</td>"
            f"<td>{m.get('winkler_90_bps', 0):.1f}</td></tr>"
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>BondMetric — Illiquid Asset Valuation & Uncertainty Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px auto; max-width: 1120px; color: #0f172a; background: #f8fafc; padding: 0 16px; }}
  h1, h2 {{ color: #0f172a; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; margin-bottom: 20px; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  .kpi {{ font-size: 1.5rem; font-weight: 700; color: #1d4ed8; }}
  .muted {{ color: #475569; font-size: 0.9rem; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.9rem; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 7px 8px; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  img {{ max-width: 100%; height: auto; border-radius: 6px; }}
  label {{ display: block; font-size: 0.85rem; margin-top: 8px; font-weight: 600; }}
  input, select {{ width: 100%; padding: 6px 8px; margin-top: 3px; border: 1px solid #cbd5e1; border-radius: 6px; box-sizing: border-box; }}
  button {{ margin-top: 12px; background: #1d4ed8; color: white; border: none; padding: 9px 14px; border-radius: 6px; cursor: pointer; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; background: #fef3c7; color: #92400e; margin-right: 4px; }}
</style>
</head>
<body>
  <h1>BondMetric — Illiquid Asset Valuation &amp; Uncertainty Calibration</h1>
  <p class="muted">Deterministic spread-over-benchmark valuation with locally adaptive Conformalized Quantile Regression (CQR) &amp; Adaptive Conformal Inference (ACI).</p>

  <div class="grid">
    <div class="card">
      <div class="muted">Walkthrough Case: {html.escape(walkthrough['instrument_id'])}</div>
      <div class="kpi">Clean Price: {walkthrough['pred_clean_price']:.3f} <span class="muted">(YTM {walkthrough['pred_yield']*100:.2f}%)</span></div>
      <p class="muted">Spread: <b>{walkthrough['pred_spread_bps']:.1f} bps</b> over G-Sec ({walkthrough['benchmark_yield']*100:.2f}%) | ModDur: <b>{walkthrough['modified_duration']:.2f}y</b> | Confidence: <b>{walkthrough['confidence_score']:.2f}</b></p>
      <div>
        <span class="badge">staleness_flag={walkthrough['flags']['staleness_flag']}</span>
        <span class="badge">ood_flag={walkthrough['flags']['ood_flag']}</span>
        <span class="badge">low_confidence={walkthrough['flags']['low_confidence_flag']}</span>
      </div>
      <table>
        <thead><tr><th>Level</th><th>Clean Price Interval</th><th>Yield Interval</th></tr></thead>
        <tbody>{interval_rows_html}</tbody>
      </table>
    </div>

    <div class="card">
      <h2>Interactive Instrument Form (API Client)</h2>
      <p class="muted">Posts to local FastAPI <code>/price</code> when running <code>uvicorn src.api.app:app</code>.</p>
      <form id="priceForm">
        <label>Rating <select id="f_rating"><option>AAA</option><option>AA+</option><option>AA</option><option>A</option><option selected>BBB+</option><option>BBB</option><option>BB</option></select></label>
        <label>Sector <select id="f_sector"><option selected>NBFC</option><option>Banking</option><option>Infra</option><option>Energy</option><option>Manufacturing</option><option>Telecom</option><option>RealEstate</option></select></label>
        <label>Coupon Rate (decimal) <input id="f_coupon" type="number" step="0.001" value="0.1045" /></label>
        <label>Maturity Date <input id="f_mat" type="date" value="{walkthrough['maturity_date']}" /></label>
        <label>Days Since Last Trade <input id="f_stale" type="number" value="60" /></label>
        <button type="button" onclick="submitPrice()">Price via /price API</button>
      </form>
      <pre id="apiOut" class="muted" style="white-space:pre-wrap;margin-top:8px;"></pre>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>Price Interval Fan (Staleness Sweep)</h2>
      <img src="data:image/png;base64,{fan_b64}" alt="Interval Fan Chart" />
    </div>
    <div class="card">
      <h2>Comparable Bonds &amp; Top SHAP Drivers</h2>
      <table><thead><tr><th>Comparable Bond</th><th>Spread</th><th>Feature Dist</th></tr></thead><tbody>{comp_rows_html}</tbody></table>
      <table style="margin-top:14px;"><thead><tr><th>Top Driver</th><th>SHAP Impact</th><th>Feature Value</th></tr></thead><tbody>{driver_rows_html}</tbody></table>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>Reliability / Calibration Diagram</h2>
      <img src="data:image/png;base64,{rel_b64}" alt="Reliability Diagram" />
    </div>
    <div class="card">
      <h2>Coverage by Generalization Segment</h2>
      <img src="data:image/png;base64,{seg_b64}" alt="Coverage by Segment" />
    </div>
  </div>

  <div class="card">
    <h2>Out-of-Sample Benchmark Summary (vs. Baselines A &amp; B)</h2>
    <table>
      <thead><tr><th>Split</th><th>Main Yield MAE (bps)</th><th>Baseline A MAE (bps)</th><th>Baseline B MAE (bps)</th><th>Main Price MAE</th><th>90% PICP</th><th>Winkler 90 (bps)</th></tr></thead>
      <tbody>{split_rows_html}</tbody>
    </table>
  </div>

<script>
async function submitPrice() {{
  const out = document.getElementById('apiOut');
  const valDate = "{walkthrough['valuation_date']}";
  const payload = {{
    instruments: [{{
      instrument_id: "UI_CUSTOM_NCD",
      valuation_date: valDate,
      maturity_date: document.getElementById('f_mat').value,
      coupon_rate: parseFloat(document.getElementById('f_coupon').value),
      coupon_freq: 2,
      day_count: "ACT/365",
      rating: document.getElementById('f_rating').value,
      sector: document.getElementById('f_sector').value,
      days_since_last_trade: parseFloat(document.getElementById('f_stale').value)
    }}],
    include_explanations: true
  }};
  try {{
    const res = await fetch('http://127.0.0.1:8000/price', {{
      method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify(payload)
    }});
    const data = await res.json();
    out.textContent = JSON.stringify(data.predictions[0], null, 2);
  }} catch (err) {{
    out.textContent = "API not running on :8000 (start with `uvicorn src.api.app:app`). Walkthrough numbers above are pre-computed offline.";
  }}
}}
</script>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out
