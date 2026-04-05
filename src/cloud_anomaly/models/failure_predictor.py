from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cloud_anomaly.config import FailureConfig, FeatureConfig


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -20, 20)
    return 1.0 / (1.0 + np.exp(-clipped))


class FailureRiskModel:
    def __init__(
        self,
        feature_config: FeatureConfig | None = None,
        config: FailureConfig | None = None,
    ) -> None:
        self.feature_config = feature_config or FeatureConfig()
        self.config = config or FailureConfig()
        self.feature_names_ = [
            "ensemble_score",
            "isolation_score",
            "lstm_score",
            "resource_stress",
            "stress_delta",
            "cpu_utilization",
            "memory_utilization",
            "disk_utilization",
            "error_rate",
            "latency_ms",
        ]
        self.model_: Pipeline | None = None
        self.uses_supervised_model_: bool = False

    def _design_matrix(self, frame: pd.DataFrame) -> pd.DataFrame:
        design = frame.copy()
        if "stress_delta" not in design.columns:
            design["stress_delta"] = design["resource_stress"].diff().fillna(0.0)
        return design[self.feature_names_].fillna(0.0)

    def fit(self, frame: pd.DataFrame, train_mask: np.ndarray) -> "FailureRiskModel":
        label_column = self.feature_config.failure_label_column
        if label_column not in frame.columns:
            return self

        y_train = frame.loc[train_mask, label_column].astype(int)
        if y_train.nunique() < 2 or y_train.sum() < 3:
            return self

        x_train = self._design_matrix(frame.loc[train_mask])
        self.model_ = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=600, class_weight="balanced")),
            ]
        )
        self.model_.fit(x_train, y_train)
        self.uses_supervised_model_ = True
        return self

    def predict_risk(self, frame: pd.DataFrame) -> np.ndarray:
        if self.model_ is not None:
            design = self._design_matrix(frame)
            return self.model_.predict_proba(design)[:, 1]

        heuristic = (
            1.35 * (frame["ensemble_score"].to_numpy() - 1.0)
            + 0.015 * frame["latency_ms"].to_numpy()
            + 0.55 * frame["error_rate"].to_numpy()
            + 0.02 * (frame["cpu_utilization"].to_numpy() + frame["memory_utilization"].to_numpy() - 120.0)
        )
        return _sigmoid(heuristic)

    def add_predictions(self, frame: pd.DataFrame) -> pd.DataFrame:
        df = frame.copy()
        df["failure_risk"] = self.predict_risk(df)
        df["predicted_failure"] = (df["failure_risk"] >= self.config.threshold).astype(int)
        df["failure_model_mode"] = "supervised-logistic" if self.uses_supervised_model_ else "heuristic-risk"
        return df

