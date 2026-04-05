from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from cloud_anomaly.dashboard import build_dashboard_html

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_PATH = PROJECT_ROOT / "outputs" / "latest_scored_metrics.csv"
DEFAULT_ALERTS_PATH = PROJECT_ROOT / "outputs" / "latest_alerts.json"

app = FastAPI(title="Cloud Anomaly Ops")


def _load_artifacts(
    results_path: Path = DEFAULT_RESULTS_PATH,
    alerts_path: Path = DEFAULT_ALERTS_PATH,
) -> tuple[pd.DataFrame | None, list[dict]]:
    if not results_path.exists():
        return None, []
    scored_frame = pd.read_csv(results_path)
    if alerts_path.exists():
        alerts = json.loads(alerts_path.read_text(encoding="utf-8"))
    else:
        alerts = []
    return scored_frame, alerts


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> JSONResponse:
    scored_frame, _ = _load_artifacts()
    if scored_frame is None:
        return JSONResponse({"message": "No scored metrics found. Run the pipeline first."}, status_code=404)
    return JSONResponse(json.loads(scored_frame.to_json(orient="records", date_format="iso")))


@app.get("/alerts")
def alerts() -> JSONResponse:
    _, alert_payload = _load_artifacts()
    return JSONResponse(alert_payload)


@app.get("/", response_class=HTMLResponse)
@app.get("/dashboard", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    scored_frame, alerts_payload = _load_artifacts()
    if scored_frame is None:
        return HTMLResponse(
            "<h1>Cloud Anomaly Ops</h1><p>No scored metrics found yet. Run the demo or pipeline first.</p>",
            status_code=404,
        )
    html_payload = build_dashboard_html(scored_frame, alerts_payload)
    return HTMLResponse(html_payload)

