from __future__ import annotations

import shutil
import unittest
import uuid
from pathlib import Path

from cloud_anomaly.config import LSTMConfig, PipelineConfig
from cloud_anomaly.pipeline import run_pipeline


class PipelineTests(unittest.TestCase):
    def test_demo_pipeline_generates_outputs(self) -> None:
        temp_dir = Path("test_output_runtime") / f"pipeline-{uuid.uuid4().hex}"
        temp_dir.mkdir(parents=True, exist_ok=True)
        try:
            config = PipelineConfig()
            config.lstm = LSTMConfig(hidden_size=10, epochs=3, learning_rate=0.004)
            artifacts = run_pipeline(
                output_dir=temp_dir,
                generate_demo_data=True,
                periods=180,
                seed=9,
                config=config,
            )

            self.assertTrue(Path(artifacts.scored_metrics_path).exists())
            self.assertTrue(Path(artifacts.dashboard_path).exists())
            self.assertIn("anomaly_metrics", artifacts.summary)
            self.assertIn("failure_metrics", artifacts.summary)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
