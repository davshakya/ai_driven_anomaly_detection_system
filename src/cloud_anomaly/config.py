from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class FeatureConfig:
    timestamp_column: str = "timestamp"
    feature_columns: list[str] = field(
        default_factory=lambda: [
            "cpu_utilization",
            "memory_utilization",
            "disk_utilization",
            "network_in",
            "network_out",
            "error_rate",
            "latency_ms",
            "resource_stress",
        ]
    )
    anomaly_label_column: str = "is_anomaly"
    failure_label_column: str = "impending_failure"
    failure_event_column: str = "failure_event"
    resample_frequency: str = "5min"
    sequence_length: int = 12
    test_fraction: float = 0.25


@dataclass(slots=True)
class IsolationForestConfig:
    contamination: float = 0.05
    random_state: int = 42
    n_estimators: int = 250


@dataclass(slots=True)
class LSTMConfig:
    hidden_size: int = 14
    learning_rate: float = 0.003
    epochs: int = 14
    gradient_clip: float = 1.0
    contamination: float = 0.05
    random_state: int = 42


@dataclass(slots=True)
class FailureConfig:
    threshold: float = 0.55


@dataclass(slots=True)
class AlertConfig:
    anomaly_threshold: float = 1.0
    failure_threshold: float = 0.55
    cooldown_periods: int = 3


@dataclass(slots=True)
class EnsembleConfig:
    isolation_weight: float = 0.55
    lstm_weight: float = 0.45


@dataclass(slots=True)
class PipelineConfig:
    output_dir: Path = Path("outputs")
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    isolation_forest: IsolationForestConfig = field(default_factory=IsolationForestConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    failure: FailureConfig = field(default_factory=FailureConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)

