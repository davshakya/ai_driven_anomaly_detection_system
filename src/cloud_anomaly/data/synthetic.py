from __future__ import annotations

import math

import numpy as np
import pandas as pd


def generate_baseline_metrics(
    periods: int = 720,
    frequency: str = "5min",
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end_time = pd.Timestamp.utcnow().floor(frequency).tz_localize(None)
    timestamps = pd.date_range(end=end_time, periods=periods, freq=frequency)

    hour_cycle = np.sin(np.linspace(0, 8 * math.pi, periods))
    burst_cycle = np.sin(np.linspace(0, 21 * math.pi, periods) + 0.8)
    trend = np.linspace(0.0, 1.0, periods)

    cpu = 48 + 14 * hour_cycle + 8 * burst_cycle + 10 * trend + rng.normal(0, 3.0, periods)
    memory = 54 + 7 * np.sin(np.linspace(0, 6 * math.pi, periods) - 0.6) + 14 * trend + rng.normal(0, 2.4, periods)
    disk = 42 + 10 * trend + rng.normal(0, 1.5, periods)
    network_in = 1200 + 280 * (hour_cycle + 1.2) + 180 * burst_cycle + rng.normal(0, 40, periods)
    network_out = 950 + 260 * (hour_cycle + 1.0) + 140 * np.cos(np.linspace(0, 9 * math.pi, periods)) + rng.normal(0, 35, periods)
    error_rate = np.clip(0.04 + 0.015 * np.maximum(cpu - 60, 0) + rng.normal(0, 0.03, periods), 0, None)
    latency = 65 + 0.8 * np.maximum(cpu - 50, 0) + 12 * np.maximum(error_rate - 0.2, 0) + rng.normal(0, 6, periods)

    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "instance_id": "vm-demo-1",
            "region": "us-central",
            "cpu_utilization": np.clip(cpu, 5, 98),
            "memory_utilization": np.clip(memory, 12, 98),
            "disk_utilization": np.clip(disk, 10, 95),
            "network_in": np.clip(network_in, 120, None),
            "network_out": np.clip(network_out, 90, None),
            "error_rate": np.clip(error_rate, 0, None),
            "latency_ms": np.clip(latency, 15, None),
            "scenario": "baseline",
            "is_anomaly": 0,
            "impending_failure": 0,
            "failure_event": 0,
        }
    )
    frame["resource_stress"] = (
        0.32 * frame["cpu_utilization"]
        + 0.28 * frame["memory_utilization"]
        + 0.15 * frame["disk_utilization"]
        + 0.18 * frame["latency_ms"].clip(upper=300) / 3.0
        + 16 * frame["error_rate"]
    ).clip(0, 100)
    return frame


def inject_spike_scenarios(
    frame: pd.DataFrame,
    spike_count: int = 8,
    max_duration: int = 6,
    seed: int = 42,
) -> pd.DataFrame:
    df = frame.copy()
    rng = np.random.default_rng(seed)
    periods = len(df)
    anomaly_mask = np.zeros(periods, dtype=bool)
    failure_mask = np.zeros(periods, dtype=bool)
    failure_events = np.zeros(periods, dtype=bool)

    if periods < max_duration + 10:
        raise ValueError("Need more periods to inject spike scenarios.")

    segment_edges = np.linspace(6, periods - max_duration - 2, spike_count + 1, dtype=int)
    starts: list[int] = []
    for index in range(spike_count):
        left = int(segment_edges[index])
        right = max(int(segment_edges[index + 1]), left + 1)
        starts.append(int(rng.integers(left, right)))
    starts = sorted(set(starts))
    if starts[-1] < int(periods * 0.78):
        starts[-1] = min(periods - max_duration - 2, int(periods * 0.82))
        starts = sorted(set(starts))

    for index, start in enumerate(starts):
        duration = int(rng.integers(3, max_duration + 1))
        end = min(start + duration, periods)
        severe_spike = index % 3 == 0 or start >= int(periods * 0.75)
        severity = float(rng.uniform(1.45, 1.85) if severe_spike else rng.uniform(1.15, 1.45))
        df.loc[start:end - 1, "cpu_utilization"] = np.clip(
            df.loc[start:end - 1, "cpu_utilization"] + rng.uniform(14, 26) * severity,
            0,
            100,
        )
        df.loc[start:end - 1, "memory_utilization"] = np.clip(
            df.loc[start:end - 1, "memory_utilization"] + rng.uniform(8, 18) * severity,
            0,
            100,
        )
        df.loc[start:end - 1, "disk_utilization"] = np.clip(
            df.loc[start:end - 1, "disk_utilization"] + rng.uniform(3, 8) * severity,
            0,
            100,
        )
        df.loc[start:end - 1, "network_in"] *= rng.uniform(1.1, 1.6)
        df.loc[start:end - 1, "network_out"] *= rng.uniform(1.05, 1.5)
        df.loc[start:end - 1, "error_rate"] += rng.uniform(0.5, 2.5) * severity
        df.loc[start:end - 1, "latency_ms"] += rng.uniform(30, 170) * severity
        anomaly_mask[start:end] = True

        if severity > 1.45:
            failure_window_start = max(0, start - 3)
            failure_mask[failure_window_start:end] = True
            failure_events[end - 1] = True

    df.loc[anomaly_mask, "scenario"] = "simulated_spike"
    df["is_anomaly"] = anomaly_mask.astype(int)
    df["impending_failure"] = failure_mask.astype(int)
    df["failure_event"] = failure_events.astype(int)
    df["resource_stress"] = (
        0.32 * df["cpu_utilization"]
        + 0.28 * df["memory_utilization"]
        + 0.15 * df["disk_utilization"]
        + 0.18 * df["latency_ms"].clip(upper=300) / 3.0
        + 16 * df["error_rate"]
    ).clip(0, 100)
    return df


def generate_synthetic_metrics(
    periods: int = 720,
    frequency: str = "5min",
    seed: int = 42,
) -> pd.DataFrame:
    baseline = generate_baseline_metrics(periods=periods, frequency=frequency, seed=seed)
    return inject_spike_scenarios(baseline, seed=seed)
