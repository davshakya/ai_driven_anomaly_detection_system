from __future__ import annotations

import unittest

from cloud_anomaly.config import FeatureConfig
from cloud_anomaly.data.preprocessing import prepare_dataset
from cloud_anomaly.data.synthetic import generate_synthetic_metrics


class PreprocessingTests(unittest.TestCase):
    def test_prepare_dataset_creates_sequences_and_splits(self) -> None:
        frame = generate_synthetic_metrics(periods=160, seed=7)
        dataset = prepare_dataset(frame, feature_config=FeatureConfig(sequence_length=8))

        self.assertGreater(len(dataset.sequences), 0)
        self.assertEqual(dataset.sequences.shape[1], 8)
        self.assertEqual(dataset.sequences.shape[2], len(dataset.feature_columns))
        self.assertTrue(dataset.train_mask.any())
        self.assertTrue(dataset.test_mask.any())
        self.assertFalse((dataset.sequence_frame[dataset.feature_columns].isna().any()).any())


if __name__ == "__main__":
    unittest.main()

