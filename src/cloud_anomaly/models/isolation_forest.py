from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from cloud_anomaly.config import IsolationForestConfig


class IsolationForestDetector:
    def __init__(self, config: IsolationForestConfig | None = None) -> None:
        self.config = config or IsolationForestConfig()
        self.model = IsolationForest(
            contamination=self.config.contamination,
            n_estimators=self.config.n_estimators,
            random_state=self.config.random_state,
        )
        self.center_: float | None = None
        self.scale_: float | None = None

    def fit(self, features: np.ndarray) -> "IsolationForestDetector":
        self.model.fit(features)
        train_scores = -self.model.score_samples(features)
        self.center_ = float(np.median(train_scores))
        upper = float(np.quantile(train_scores, 1 - self.config.contamination))
        self.scale_ = max(upper - self.center_, 1e-6)
        return self

    def raw_scores(self, features: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(features)

    def normalized_scores(self, features: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("IsolationForestDetector must be fit before scoring.")
        raw = self.raw_scores(features)
        return np.clip((raw - self.center_) / self.scale_, 0.0, None)

