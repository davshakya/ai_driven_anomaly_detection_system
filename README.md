# Cloud Anomaly Ops

Cloud Anomaly Ops is a Python project that detects unusual cloud resource behavior, estimates failure risk, raises alerts, and publishes a lightweight dashboard from time-series monitoring data.

## What it covers

- Historical metric ingestion from exported CSV files
- Time-series preprocessing and feature engineering
- Anomaly detection with Isolation Forest and a NumPy-based LSTM predictor
- Failure-risk scoring from anomaly context
- Monitoring-agent collection for cloud instances
- Automated alert generation with cooldown handling
- Static HTML dashboard generation and FastAPI serving
- Precision and false-positive evaluation against simulated spikes

## Project layout

```text
src/cloud_anomaly/
  agent.py            Monitoring agent for cloud instances
  alerts.py           Alert policies and sinks
  api.py              FastAPI app for metrics, alerts, and dashboard
  cli.py              Command-line entry point
  config.py           Dataclass-based project settings
  dashboard.py        Static HTML dashboard rendering
  evaluation.py       Precision, recall, false-positive metrics
  pipeline.py         End-to-end training, scoring, alerting, reporting
  data/
    collectors.py     CSV ingestion and cloud-export normalization
    preprocessing.py  Resampling, scaling, sequence preparation
    synthetic.py      Synthetic cloud metrics and spike simulation
  models/
    ensemble.py       Fusion of Isolation Forest and LSTM anomaly scores
    failure_predictor.py
    isolation_forest.py
    lstm.py
```

## Quick start

```powershell
python -m pip install -e .
cloud-anomaly demo --periods 480
python -m unittest discover -s tests -v
python -m uvicorn cloud_anomaly.api:app --reload
```

The demo command generates synthetic historical metrics with injected spikes, trains both anomaly detectors, evaluates precision and false positives, writes alerts, and builds a dashboard in `outputs/`.

## Typical workflow

1. Export monitoring data from CloudWatch, Azure Monitor, or Google Cloud Monitoring as CSV.
2. Run `cloud-anomaly run --input path\to\metrics.csv`.
3. Review `outputs/latest_scored_metrics.csv`, `outputs/latest_summary.json`, and `outputs/dashboard.html`.
4. Deploy the monitoring agent to instances and point it at your service URL for live latency/error probes.
5. Serve the API app or publish the generated dashboard through your preferred cloud platform.

## Monitoring agent

The monitoring agent collects CPU, memory, disk, and network counters, probes an optional service URL, and appends canonical metric rows to a CSV stream that can be ingested by the pipeline later.

```powershell
cloud-anomaly agent --output outputs\agent_metrics.csv --interval 60 --iterations 5 --probe-url https://example.internal/health
```

## Deployment notes

- `Dockerfile` packages the FastAPI dashboard/API service.
- `deploy/cloud_anomaly_agent.service` runs the agent as a Linux systemd service.
- `docs/cloud_deployment.md` describes a reference rollout for cloud VMs, alert webhooks, and dashboard exposure.

## Assumptions

- Input CSVs represent a single canonical resource or a pre-aggregated instance group.
- Failure prediction is supervised only when `impending_failure` labels are present.
- The built-in LSTM is intentionally lightweight so the project stays runnable without TensorFlow or PyTorch.
