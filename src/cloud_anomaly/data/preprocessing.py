from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from cloud_anomaly.config import FeatureConfig


@dataclass(slots=True)
class PreparedDataset:
    frame: pd.DataFrame
    feature_columns: list[str]
    scaled_features: np.ndarray
    sequences: np.ndarray
    sequence_targets: np.ndarray
    sequence_positions: np.ndarray
    sequence_frame: pd.DataFrame
    train_mask: np.ndarray
    test_mask: np.ndarray
    scaler: StandardScaler


def resample_and_fill(frame: pd.DataFrame, feature_config: FeatureConfig) -> pd.DataFrame:
    df = frame.copy()
    timestamp_column = feature_config.timestamp_column
    df[timestamp_column] = pd.to_datetime(df[timestamp_column], errors="coerce")
    df = df.dropna(subset=[timestamp_column]).sort_values(timestamp_column).set_index(timestamp_column)

    numeric_columns = [column for column in df.columns if pd.api.types.is_numeric_dtype(df[column])]
    label_columns = [
        feature_config.anomaly_label_column,
        feature_config.failure_label_column,
        feature_config.failure_event_column,
    ]
    measurement_columns = [column for column in numeric_columns if column not in label_columns]
    metadata_columns = [column for column in df.columns if column not in numeric_columns]

    resampled_measurements = df[measurement_columns].resample(feature_config.resample_frequency).mean()
    resampled_labels = df[label_columns].resample(feature_config.resample_frequency).max()
    if metadata_columns:
        resampled_metadata = df[metadata_columns].resample(feature_config.resample_frequency).agg("last").ffill()
        resampled = pd.concat([resampled_metadata, resampled_measurements, resampled_labels], axis=1)
    else:
        resampled = pd.concat([resampled_measurements, resampled_labels], axis=1)

    for column in feature_config.feature_columns:
        if column not in resampled.columns:
            resampled[column] = np.nan
    resampled[feature_config.feature_columns] = (
        resampled[feature_config.feature_columns]
        .interpolate(method="time", limit_direction="both")
        .ffill()
        .bfill()
    )
    resampled[label_columns] = resampled[label_columns].fillna(0).astype(int)

    if "resource_stress" in resampled.columns:
        resampled["stress_delta"] = resampled["resource_stress"].diff().fillna(0.0)
    else:
        resampled["stress_delta"] = 0.0
    resampled["network_total"] = resampled.get("network_in", 0).fillna(0) + resampled.get("network_out", 0).fillna(0)
    return resampled.reset_index()


def build_sequences(values: np.ndarray, lookback: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sequences: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    positions: list[int] = []
    for index in range(lookback, len(values)):
        sequences.append(values[index - lookback:index])
        targets.append(values[index])
        positions.append(index)
    if not sequences:
        raise ValueError("Not enough rows to build sequences. Increase the dataset size or lower sequence_length.")
    return np.asarray(sequences, dtype=float), np.asarray(targets, dtype=float), np.asarray(positions, dtype=int)


def prepare_dataset(frame: pd.DataFrame, feature_config: FeatureConfig | None = None) -> PreparedDataset:
    feature_config = feature_config or FeatureConfig()
    clean_frame = resample_and_fill(frame, feature_config)
    split_index = max(int(len(clean_frame) * (1 - feature_config.test_fraction)), feature_config.sequence_length + 1)

    scaler = StandardScaler()
    scaler.fit(clean_frame.loc[: split_index - 1, feature_config.feature_columns])
    scaled_features = scaler.transform(clean_frame[feature_config.feature_columns])
    sequences, targets, positions = build_sequences(scaled_features, feature_config.sequence_length)

    train_mask = positions < split_index
    test_mask = ~train_mask
    sequence_frame = clean_frame.iloc[positions].reset_index(drop=True)
    return PreparedDataset(
        frame=clean_frame,
        feature_columns=feature_config.feature_columns,
        scaled_features=scaled_features,
        sequences=sequences,
        sequence_targets=targets,
        sequence_positions=positions,
        sequence_frame=sequence_frame,
        train_mask=train_mask,
        test_mask=test_mask,
        scaler=scaler,
    )
