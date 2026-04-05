from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cloud_anomaly.config import EnsembleConfig
from cloud_anomaly.models.isolation_forest import IsolationForestDetector
from cloud_anomaly.models.lstm import LSTMAnomalyDetector


@dataclass(slots=True)
class EnsembleScores:
    isolation_score: np.ndarray
    lstm_score: np.ndarray
    ensemble_score: np.ndarray
    predicted_anomaly: np.ndarray


class EnsembleAnomalyDetector:
    def __init__(
        self,
        isolation_detector: IsolationForestDetector,
        lstm_detector: LSTMAnomalyDetector,
        config: EnsembleConfig | None = None,
    ) -> None:
        self.isolation_detector = isolation_detector
        self.lstm_detector = lstm_detector
        self.config = config or EnsembleConfig()

    def fit(self, features: np.ndarray, sequences: np.ndarray, targets: np.ndarray) -> "EnsembleAnomalyDetector":
        self.isolation_detector.fit(features)
        self.lstm_detector.fit(sequences, targets)
        return self

    def score(self, features: np.ndarray, sequences: np.ndarray, targets: np.ndarray) -> EnsembleScores:
        isolation_score = self.isolation_detector.normalized_scores(features)
        lstm_score = self.lstm_detector.normalized_scores(sequences, targets)
        ensemble_score = (
            self.config.isolation_weight * isolation_score + self.config.lstm_weight * lstm_score
        )
        predicted_anomaly = ensemble_score >= 1.0
        return EnsembleScores(
            isolation_score=isolation_score,
            lstm_score=lstm_score,
            ensemble_score=ensemble_score,
            predicted_anomaly=predicted_anomaly,
        )

