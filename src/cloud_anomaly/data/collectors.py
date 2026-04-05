from __future__ import annotations

from pathlib import Path

import pandas as pd

from cloud_anomaly.config import FeatureConfig


CANONICAL_COLUMN_MAP = {
    "timestamp": "timestamp",
    "timegenerated": "timestamp",
    "time": "timestamp",
    "datetime": "timestamp",
    "cpuutilization": "cpu_utilization",
    "cpu": "cpu_utilization",
    "memoryutilization": "memory_utilization",
    "memory": "memory_utilization",
    "diskutilization": "disk_utilization",
    "disk": "disk_utilization",
    "networkin": "network_in",
    "networkinbytes": "network_in",
    "ingress": "network_in",
    "networkout": "network_out",
    "networkoutbytes": "network_out",
    "egress": "network_out",
    "errorrate": "error_rate",
    "errors": "error_rate",
    "latency": "latency_ms",
    "latencyms": "latency_ms",
    "resourcestress": "resource_stress",
    "instanceid": "instance_id",
    "resourceid": "instance_id",
    "region": "region",
    "isanomaly": "is_anomaly",
    "impendingfailure": "impending_failure",
    "failureevent": "failure_event",
}


def _normalize_name(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def canonicalize_metrics_frame(
    frame: pd.DataFrame,
    feature_config: FeatureConfig | None = None,
) -> pd.DataFrame:
    feature_config = feature_config or FeatureConfig()
    rename_map: dict[str, str] = {}
    for column in frame.columns:
        normalized = _normalize_name(column)
        if normalized in CANONICAL_COLUMN_MAP:
            rename_map[column] = CANONICAL_COLUMN_MAP[normalized]
    df = frame.rename(columns=rename_map).copy()
    if feature_config.timestamp_column not in df.columns:
        raise ValueError("Input data must include a timestamp column.")

    df[feature_config.timestamp_column] = pd.to_datetime(df[feature_config.timestamp_column], errors="coerce")
    df = df.dropna(subset=[feature_config.timestamp_column]).sort_values(feature_config.timestamp_column)

    for column in feature_config.feature_columns:
        if column not in df.columns:
            df[column] = float("nan")

    for label_column in (
        feature_config.anomaly_label_column,
        feature_config.failure_label_column,
        feature_config.failure_event_column,
    ):
        if label_column not in df.columns:
            df[label_column] = 0

    if "instance_id" not in df.columns:
        df["instance_id"] = "default-instance"
    if "region" not in df.columns:
        df["region"] = "unknown-region"

    ordered_columns = [
        feature_config.timestamp_column,
        "instance_id",
        "region",
        *feature_config.feature_columns,
        feature_config.anomaly_label_column,
        feature_config.failure_label_column,
        feature_config.failure_event_column,
    ]
    remaining_columns = [column for column in df.columns if column not in ordered_columns]
    return df[ordered_columns + remaining_columns].reset_index(drop=True)


def load_metrics_csv(path: str | Path, feature_config: FeatureConfig | None = None) -> pd.DataFrame:
    csv_path = Path(path)
    frame = pd.read_csv(csv_path)
    return canonicalize_metrics_frame(frame, feature_config=feature_config)
