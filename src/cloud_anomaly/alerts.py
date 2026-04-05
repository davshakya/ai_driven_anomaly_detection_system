from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable
from urllib import request

import pandas as pd

from cloud_anomaly.config import AlertConfig


@dataclass(slots=True)
class AlertRecord:
    timestamp: str
    instance_id: str
    region: str
    alert_type: str
    severity: str
    message: str
    anomaly_score: float
    failure_risk: float


class AlertManager:
    def __init__(self, config: AlertConfig | None = None) -> None:
        self.config = config or AlertConfig()

    def generate(self, scored_frame: pd.DataFrame) -> list[AlertRecord]:
        alerts: list[AlertRecord] = []
        last_alert_index: dict[str, int] = {}

        for row_index, row in scored_frame.reset_index(drop=True).iterrows():
            anomaly_trigger = float(row["ensemble_score"]) >= self.config.anomaly_threshold
            failure_trigger = float(row["failure_risk"]) >= self.config.failure_threshold
            if not anomaly_trigger and not failure_trigger:
                continue

            alert_type = "failure-risk" if failure_trigger else "anomaly"
            previous_index = last_alert_index.get(alert_type)
            if previous_index is not None and row_index - previous_index < self.config.cooldown_periods:
                continue

            severity = "critical" if failure_trigger else "warning"
            message = (
                f"Potential failure risk {row['failure_risk']:.2f} on {row['instance_id']}"
                if failure_trigger
                else f"Anomalous resource usage score {row['ensemble_score']:.2f} on {row['instance_id']}"
            )
            alerts.append(
                AlertRecord(
                    timestamp=str(row["timestamp"]),
                    instance_id=str(row.get("instance_id", "unknown-instance")),
                    region=str(row.get("region", "unknown-region")),
                    alert_type=alert_type,
                    severity=severity,
                    message=message,
                    anomaly_score=float(row["ensemble_score"]),
                    failure_risk=float(row["failure_risk"]),
                )
            )
            last_alert_index[alert_type] = row_index
        return alerts


class JsonAlertSink:
    def write(self, alerts: Iterable[AlertRecord], path: str | Path) -> None:
        payload = [asdict(alert) for alert in alerts]
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


class WebhookAlertSink:
    def send(self, alerts: Iterable[AlertRecord], webhook_url: str, timeout: int = 5) -> None:
        payload = json.dumps([asdict(alert) for alert in alerts]).encode("utf-8")
        req = request.Request(
            webhook_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with request.urlopen(req, timeout=timeout):
            return
