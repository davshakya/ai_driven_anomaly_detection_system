# Cloud Deployment Guide

## Reference architecture

1. Export historical metrics from your cloud monitor into canonical CSV files or stream agent data into object storage.
2. Run the anomaly pipeline as a scheduled job on a VM, container app, or Kubernetes CronJob.
3. Publish the FastAPI dashboard behind a load balancer or internal ingress.
4. Forward alert payloads to email, Slack, Teams, PagerDuty, or a webhook endpoint.
5. Deploy the monitoring agent onto each VM or auto-scaling node pool to capture live CPU, memory, disk, network, and service-latency metrics.

## Suggested rollout

- AWS:
  Export CloudWatch metrics with `GetMetricData`, store CSV in S3, run the pipeline in ECS/Fargate or EC2, and ship alerts through EventBridge or a webhook.
- Azure:
  Export Azure Monitor metrics to Storage, schedule the pipeline on Container Apps or a VM, and forward alerts to Logic Apps.
- Google Cloud:
  Export Cloud Monitoring metrics into Cloud Storage or BigQuery extracts, run the pipeline on Cloud Run jobs or GCE, and forward alerts through Pub/Sub-backed webhooks.

## Container deployment

```bash
docker build -t cloud-anomaly-ops .
docker run -p 8000:8000 -v $(pwd)/outputs:/app/outputs cloud-anomaly-ops
```

Before starting the API container, generate artifacts locally or in a scheduled training job:

```bash
python -m cloud_anomaly.cli demo --output-dir outputs
python -m uvicorn cloud_anomaly.api:app --host 0.0.0.0 --port 8000
```

## Agent deployment on Linux VMs

1. Copy the repo or package onto the target VM.
2. Adjust the `ExecStart` path in `deploy/cloud_anomaly_agent.service`.
3. Install and enable the unit:

```bash
sudo cp deploy/cloud_anomaly_agent.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now cloud_anomaly_agent.service
```

## Operational guidance

- Retrain on a sliding window of recent healthy metrics to keep seasonality current.
- Tune `contamination`, alert thresholds, and cooldown periods per workload.
- Store `latest_summary.json` in object storage so operations teams can review precision and false positives after each run.
- If your environment tracks incidents, populate `impending_failure` from historical outages so the failure-risk model can switch from heuristic mode to supervised mode.

