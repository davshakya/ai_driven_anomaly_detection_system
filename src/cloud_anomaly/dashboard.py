from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd


def _polyline_points(values: list[float], width: int = 820, height: int = 220, padding: int = 18) -> str:
    if not values:
        return ""
    min_value = min(values)
    max_value = max(values)
    value_span = max(max_value - min_value, 1e-6)
    x_step = (width - 2 * padding) / max(len(values) - 1, 1)
    points: list[str] = []
    for index, value in enumerate(values):
        x = padding + index * x_step
        y = height - padding - ((value - min_value) / value_span) * (height - 2 * padding)
        points.append(f"{x:.2f},{y:.2f}")
    return " ".join(points)


def _marker_circles(
    values: list[float],
    mask: list[bool],
    color: str,
    width: int = 820,
    height: int = 220,
    padding: int = 18,
) -> str:
    if not values:
        return ""
    min_value = min(values)
    max_value = max(values)
    value_span = max(max_value - min_value, 1e-6)
    x_step = (width - 2 * padding) / max(len(values) - 1, 1)
    circles: list[str] = []
    for index, (value, is_highlighted) in enumerate(zip(values, mask, strict=True)):
        if not is_highlighted:
            continue
        x = padding + index * x_step
        y = height - padding - ((value - min_value) / value_span) * (height - 2 * padding)
        circles.append(f"<circle cx='{x:.2f}' cy='{y:.2f}' r='4' fill='{color}' />")
    return "".join(circles)


def build_dashboard_html(
    scored_frame: pd.DataFrame,
    alerts: list[dict[str, Any]] | list[Any],
    anomaly_metrics: dict[str, Any] | None = None,
    failure_metrics: dict[str, Any] | None = None,
) -> str:
    anomaly_metrics = anomaly_metrics or {}
    failure_metrics = failure_metrics or {}

    recent = scored_frame.tail(120).copy()
    recent["timestamp"] = pd.to_datetime(recent["timestamp"]).dt.strftime("%Y-%m-%d %H:%M")

    stress_values = recent["resource_stress"].astype(float).tolist()
    score_values = recent["ensemble_score"].astype(float).tolist()
    risk_values = recent["failure_risk"].astype(float).tolist()
    anomaly_mask = recent["predicted_anomaly"].astype(bool).tolist()
    failure_mask = recent["predicted_failure"].astype(bool).tolist()

    latest = recent.iloc[-1]
    normalized_alerts = list(alerts)
    alert_rows = []
    for alert in normalized_alerts[-12:][::-1]:
        if hasattr(alert, "__dict__"):
            alert = alert.__dict__
        alert_rows.append(
            "<tr>"
            f"<td>{html.escape(str(alert['timestamp']))}</td>"
            f"<td>{html.escape(str(alert['severity']))}</td>"
            f"<td>{html.escape(str(alert['alert_type']))}</td>"
            f"<td>{html.escape(str(alert['message']))}</td>"
            "</tr>"
        )

    def metric_card(title: str, value: str, detail: str) -> str:
        return (
            "<div class='card'>"
            f"<div class='label'>{html.escape(title)}</div>"
            f"<div class='value'>{html.escape(value)}</div>"
            f"<div class='detail'>{html.escape(detail)}</div>"
            "</div>"
        )

    cards = [
        metric_card("Latest anomaly score", f"{latest['ensemble_score']:.2f}", "Combined Isolation Forest + LSTM score"),
        metric_card("Latest failure risk", f"{latest['failure_risk']:.2f}", str(latest["failure_model_mode"])),
        metric_card("Anomaly precision", f"{anomaly_metrics.get('precision', 0):.2f}", f"FPR {anomaly_metrics.get('false_positive_rate', 0):.2f}"),
        metric_card("Failure precision", f"{failure_metrics.get('precision', 0):.2f}", f"Recall {failure_metrics.get('recall', 0):.2f}"),
        metric_card("Generated alerts", str(len(normalized_alerts)), "Cooldown aware"),
        metric_card("Predicted failures", str(int(scored_frame['predicted_failure'].sum())), "Across the scored horizon"),
    ]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Cloud Anomaly Ops Dashboard</title>
  <style>
    :root {{
      --ink: #17212b;
      --muted: #59708a;
      --surface: #fbfbf8;
      --panel: #ffffff;
      --line: #d7e1e8;
      --accent: #0d7c86;
      --alert: #cb4b16;
      --risk: #b81d6d;
      --shadow: 0 18px 42px rgba(23, 33, 43, 0.08);
    }}
    body {{
      margin: 0;
      font-family: "Segoe UI", Tahoma, sans-serif;
      background: linear-gradient(180deg, #f2f7f5 0%, #fbfbf8 42%, #eef5f7 100%);
      color: var(--ink);
    }}
    .wrap {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 28px 20px 56px;
    }}
    .hero {{
      background: radial-gradient(circle at top left, rgba(13, 124, 134, 0.14), transparent 40%),
                  linear-gradient(135deg, #ffffff 0%, #f1f7f6 100%);
      border: 1px solid var(--line);
      border-radius: 22px;
      padding: 28px;
      box-shadow: var(--shadow);
    }}
    h1 {{
      margin: 0 0 10px;
      font-size: 2rem;
      letter-spacing: -0.03em;
    }}
    p {{
      color: var(--muted);
      line-height: 1.6;
      margin: 0;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 14px;
      margin-top: 18px;
    }}
    .card, .panel {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 18px;
      box-shadow: var(--shadow);
    }}
    .card {{
      padding: 16px;
    }}
    .label {{
      font-size: 0.85rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    .value {{
      font-size: 2rem;
      margin-top: 6px;
      font-weight: 700;
    }}
    .detail {{
      margin-top: 8px;
      color: var(--muted);
      font-size: 0.9rem;
    }}
    .charts {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 18px;
      margin-top: 22px;
    }}
    .panel {{
      padding: 18px;
    }}
    .panel h2 {{
      margin: 0 0 12px;
      font-size: 1.05rem;
    }}
    svg {{
      width: 100%;
      height: auto;
      border-radius: 12px;
      background: #fcfffd;
      border: 1px solid #edf2f5;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.92rem;
    }}
    th, td {{
      text-align: left;
      padding: 10px 8px;
      border-bottom: 1px solid var(--line);
      vertical-align: top;
    }}
    th {{
      color: var(--muted);
      font-size: 0.84rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <h1>Cloud Anomaly Ops</h1>
      <p>AI-assisted monitoring for unusual resource usage, potential failures, alert generation, and post-run evaluation. The charts below show the most recent scored time window.</p>
      <div class="grid">
        {"".join(cards)}
      </div>
    </section>

    <section class="charts">
      <div class="panel">
        <h2>Resource stress with predicted anomaly markers</h2>
        <svg viewBox="0 0 820 220" preserveAspectRatio="none">
          <polyline points="{_polyline_points(stress_values)}" fill="none" stroke="var(--accent)" stroke-width="3" />
          {_marker_circles(stress_values, anomaly_mask, "#cb4b16")}
        </svg>
      </div>

      <div class="panel">
        <h2>Ensemble anomaly score</h2>
        <svg viewBox="0 0 820 220" preserveAspectRatio="none">
          <polyline points="{_polyline_points(score_values)}" fill="none" stroke="#cb4b16" stroke-width="3" />
          {_marker_circles(score_values, anomaly_mask, "#17212b")}
        </svg>
      </div>

      <div class="panel">
        <h2>Failure risk</h2>
        <svg viewBox="0 0 820 220" preserveAspectRatio="none">
          <polyline points="{_polyline_points(risk_values)}" fill="none" stroke="#b81d6d" stroke-width="3" />
          {_marker_circles(risk_values, failure_mask, "#0d7c86")}
        </svg>
      </div>

      <div class="panel">
        <h2>Recent alerts</h2>
        <table>
          <thead>
            <tr>
              <th>Timestamp</th>
              <th>Severity</th>
              <th>Type</th>
              <th>Message</th>
            </tr>
          </thead>
          <tbody>
            {"".join(alert_rows) if alert_rows else "<tr><td colspan='4'>No alerts generated.</td></tr>"}
          </tbody>
        </table>
      </div>
    </section>
  </div>
</body>
</html>"""


def write_dashboard(
    scored_frame: pd.DataFrame,
    alerts: list[dict[str, Any]] | list[Any],
    destination: str | Path,
    anomaly_metrics: dict[str, Any] | None = None,
    failure_metrics: dict[str, Any] | None = None,
) -> Path:
    path = Path(destination)
    html_payload = build_dashboard_html(
        scored_frame=scored_frame,
        alerts=alerts,
        anomaly_metrics=anomaly_metrics,
        failure_metrics=failure_metrics,
    )
    path.write_text(html_payload, encoding="utf-8")
    return path
