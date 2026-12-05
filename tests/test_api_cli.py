"""Tests for Phase 4 CLI, FastAPI endpoints, walkthrough, and HTML report."""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd

from src.api.app import app, get_model_bundle
from src.cli import main as cli_main
from src.data import build_splits, generate_sample_dataset
from src.models import MarketContext, SpreadValuationModel
from src.models.artifact import save_model_bundle
from src.ui.report import build_walkthrough_case, generate_html_report


def _call_asgi(
    method: str, path: str, body_obj: dict[str, Any] | None = None
) -> tuple[int, dict[str, Any]]:
    """Invoke ASGI app in-process without socketpair-dependent event loops."""
    raw_body = json.dumps(body_obj).encode("utf-8") if body_obj is not None else b""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(raw_body)).encode("ascii")),
        ],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    sent: list[dict[str, Any]] = []
    body_sent = False

    async def receive() -> dict[str, Any]:
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(msg: dict[str, Any]) -> None:
        sent.append(msg)

    coro = app(scope, receive, send)
    try:
        while True:
            coro.send(None)
    except StopIteration:
        pass

    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    payload = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return int(status), json.loads(payload.decode("utf-8"))


def test_cli_api_walkthrough_and_report(tmp_path, monkeypatch) -> None:
    ds = generate_sample_dataset(seed=42, n_days=220, n_issuers=60, obs_stride_days=5)
    splits = build_splits(ds.observations_df, seed=42)
    ctx = MarketContext(curve_df=ds.curve_df, trades_df=ds.trades_df)
    model = SpreadValuationModel(n_estimators=80).fit(
        splits.train_df, cal_df=splits.cal_df, market_context=ctx
    )
    bundle_path = tmp_path / "bundle.joblib"
    save_model_bundle(model, ctx, bundle_path)

    # 1) CLI price test on CSV with missing optional fields
    in_csv = tmp_path / "input.csv"
    out_csv = tmp_path / "output.csv"
    pd.DataFrame(
        [
            {
                "instrument_id": "NCD_WALKTHROUGH",
                "valuation_date": "2024-06-14",
                "maturity_date": "2028-06-14",
                "coupon_rate": 0.1045,
                "coupon_freq": 2,
                "day_count": "ACT/365",
                "rating": "BBB+",
                "sector": "NBFC",
                "days_since_last_trade": 60.0,
                "last_trade_yield": 0.106,
            },
            {
                "instrument_id": "MINIMAL_MISSING",
                "valuation_date": "2024-06-14",
                "maturity_date": "2027-06-14",
                "coupon_rate": 0.09,
                "coupon_freq": 1,
                "day_count": "30/360",
            },
        ]
    ).to_csv(in_csv, index=False)

    rc = cli_main(
        ["price", "--input", str(in_csv), "--output", str(out_csv), "--model-path", str(bundle_path)]
    )
    assert rc == 0
    out_df = pd.read_csv(out_csv)
    assert len(out_df) == 2
    assert {
        "pred_clean_price",
        "pred_yield",
        "price_lower_90",
        "price_upper_90",
        "confidence_score",
        "top_drivers",
    }.issubset(out_df.columns)
    assert out_df.loc[1, "missing_data_flag"] == True  # noqa: E712

    # 2) FastAPI /health and /price tests via in-process ASGI driver
    monkeypatch.setenv("BONDMETRIC_MODEL_PATH", str(bundle_path))
    get_model_bundle.cache_clear()

    status_h, body_h = _call_asgi("GET", "/health")
    assert status_h == 200
    assert body_h["status"] == "ok"

    # Empty batch
    status_e, body_e = _call_asgi("POST", "/price", {"instruments": []})
    assert status_e == 200
    assert body_e["count"] == 0

    # Valid batch with missing optional fields
    status_p, body_p = _call_asgi(
        "POST",
        "/price",
        {
            "instruments": [
                {
                    "instrument_id": "NCD_BBB+_4Y",
                    "valuation_date": "2024-06-14",
                    "maturity_date": "2028-06-14",
                    "coupon_rate": 0.1045,
                    "coupon_freq": 2,
                    "day_count": "ACT/365",
                    "rating": "BBB+",
                    "sector": "NBFC",
                    "days_since_last_trade": 60.0,
                }
            ]
        },
    )
    assert status_p == 200
    assert body_p["count"] == 1
    assert len(body_p["predictions"][0]["intervals"]) == 4

    # Schema violation -> 422
    status_bad, _ = _call_asgi(
        "POST",
        "/price",
        {
            "instruments": [
                {
                    "instrument_id": "BAD",
                    "valuation_date": "2024-06-14",
                    "maturity_date": "2028-06-14",
                    "coupon_rate": 0.08,
                    "coupon_freq": 7,
                    "day_count": "30/360",
                }
            ]
        },
    )
    assert status_bad == 422

    # 3) Walkthrough & HTML report
    wt = build_walkthrough_case(model, ctx)
    assert wt["confidence_score"] > 0.0 and wt["flags"]["staleness_flag"] is True
    dummy_metrics = {
        "reliability_diagram": {
            "temporal": {"cov_50": 0.52, "cov_80": 0.81, "cov_90": 0.91, "cov_95": 0.96}
        },
        "segment_cov90": {"Temporal": 0.91, "Unseen Issuer": 0.90, "Illiquid": 0.92},
        "splits": {
            "temporal": {
                "lgbm_spread_cqr": {
                    "yield_mae_bps": 19.0,
                    "price_mae": 0.65,
                    "cov_90": 0.91,
                    "winkler_90_bps": 180.0,
                },
                "baseline_a_last_trade": {"yield_mae_bps": 45.0},
                "baseline_b_matrix_pricing": {"yield_mae_bps": 23.0},
            }
        },
    }
    report_path = generate_html_report(wt, dummy_metrics, output_path=tmp_path / "report.html")
    assert report_path.exists() and os.path.getsize(report_path) > 5000
    get_model_bundle.cache_clear()
