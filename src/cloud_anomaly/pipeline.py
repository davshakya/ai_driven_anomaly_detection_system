from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from cloud_anomaly.alerts import AlertManager, JsonAlertSink
from cloud_anomaly.config import PipelineConfig
from cloud_anomaly.dashboard import write_dashboard
from cloud_anomaly.data.collectors import canonicalize_metrics_frame, load_metrics_csv
from cloud_anomaly.data.preprocessing import prepare_dataset
from cloud_anomaly.data.synthetic import generate_synthetic_metrics
from cloud_anomaly.evaluation import binary_classification_metrics
from cloud_anomaly.models.ensemble import EnsembleAnomalyDetector
from cloud_anomaly.models.failure_predictor import FailureRiskModel
from cloud_anomaly.models.isolation_forest import IsolationForestDetector
from cloud_anomaly.models.lstm import LSTMAnomalyDetector


@dataclass(slots=True)
class PipelineArtifacts:
    historical_metrics_path: Path
    scored_metrics_path: Path
    alerts_path: Path
    dashboard_path: Path
    summary_path: Path
    summary: dict[str, Any]


def _write_summary(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def run_pipeline(
    input_path: str | Path | None = None,
    output_dir: str | Path = "outputs",
    config: PipelineConfig | None = None,
    dataframe: pd.DataFrame | None = None,
    generate_demo_data: bool = False,
    periods: int = 720,
    frequency: str = "5min",
    seed: int = 42,
) -> PipelineArtifacts:
    config = config or PipelineConfig()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if dataframe is not None:
        historical_frame = canonicalize_metrics_frame(dataframe, feature_config=config.feature)
        historical_metrics_path = output_path / "historical_metrics.csv"
        historical_frame.to_csv(historical_metrics_path, index=False)
    elif input_path is not None:
        historical_metrics_path = Path(input_path)
        historical_frame = load_metrics_csv(historical_metrics_path, feature_config=config.feature)
    elif generate_demo_data:
        historical_frame = generate_synthetic_metrics(periods=periods, frequency=frequency, seed=seed)
        historical_metrics_path = output_path / "historical_metrics.csv"
        historical_frame.to_csv(historical_metrics_path, index=False)
    else:
        raise ValueError("Provide an input_path, dataframe, or set generate_demo_data=True.")

    dataset = prepare_dataset(historical_frame, feature_config=config.feature)
    isolation = IsolationForestDetector(config=config.isolation_forest)
    lstm = LSTMAnomalyDetector(input_size=len(dataset.feature_columns), config=config.lstm)
    ensemble = EnsembleAnomalyDetector(isolation, lstm, config=config.ensemble)

    ensemble.fit(
        dataset.sequence_targets[dataset.train_mask],
        dataset.sequences[dataset.train_mask],
        dataset.sequence_targets[dataset.train_mask],
    )
    scores = ensemble.score(dataset.sequence_targets, dataset.sequences, dataset.sequence_targets)

    scored_frame = dataset.sequence_frame.copy()
    scored_frame["split"] = ["train" if flag else "test" for flag in dataset.train_mask]
    scored_frame["isolation_score"] = scores.isolation_score
    scored_frame["lstm_score"] = scores.lstm_score
    scored_frame["ensemble_score"] = scores.ensemble_score
    scored_frame["predicted_anomaly"] = scores.predicted_anomaly.astype(int)
    scored_frame["stress_delta"] = scored_frame["resource_stress"].diff().fillna(0.0)

    failure_model = FailureRiskModel(feature_config=config.feature, config=config.failure)
    failure_model.fit(scored_frame, dataset.train_mask)
    scored_frame = failure_model.add_predictions(scored_frame)

    test_frame = scored_frame.loc[dataset.test_mask].reset_index(drop=True)
    anomaly_metrics = binary_classification_metrics(
        test_frame[config.feature.anomaly_label_column].to_numpy(),
        test_frame["predicted_anomaly"].to_numpy(),
    )
    failure_metrics = binary_classification_metrics(
        test_frame[config.feature.failure_label_column].to_numpy(),
        test_frame["predicted_failure"].to_numpy(),
    )

    alert_manager = AlertManager(config=config.alerts)
    alerts = alert_manager.generate(scored_frame)
    alerts_path = output_path / "latest_alerts.json"
    JsonAlertSink().write(alerts, alerts_path)

    scored_metrics_path = output_path / "latest_scored_metrics.csv"
    scored_frame.to_csv(scored_metrics_path, index=False)

    dashboard_path = output_path / "dashboard.html"
    write_dashboard(
        scored_frame=scored_frame,
        alerts=[asdict(alert) for alert in alerts],
        destination=dashboard_path,
        anomaly_metrics=anomaly_metrics,
        failure_metrics=failure_metrics,
    )

    summary = {
        "anomaly_metrics": anomaly_metrics,
        "failure_metrics": failure_metrics,
        "rows_historical": int(len(historical_frame)),
        "rows_scored": int(len(scored_frame)),
        "alerts_generated": len(alerts),
        "config": {
            "sequence_length": config.feature.sequence_length,
            "resample_frequency": config.feature.resample_frequency,
            "isolation_forest": asdict(config.isolation_forest),
            "lstm": asdict(config.lstm),
            "failure": asdict(config.failure),
            "ensemble": asdict(config.ensemble),
            "alerts": asdict(config.alerts),
        },
        "artifacts": {
            "historical_metrics": str(historical_metrics_path),
            "scored_metrics": str(scored_metrics_path),
            "alerts": str(alerts_path),
            "dashboard": str(dashboard_path),
        },
    }
    summary_path = output_path / "latest_summary.json"
    _write_summary(summary_path, summary)

    return PipelineArtifacts(
        historical_metrics_path=historical_metrics_path,
        scored_metrics_path=scored_metrics_path,
        alerts_path=alerts_path,
        dashboard_path=dashboard_path,
        summary_path=summary_path,
        summary=summary,
    )

