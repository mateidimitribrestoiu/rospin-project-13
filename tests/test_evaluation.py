"""Reliability checks for evaluation and early-season truncation."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEEP_LEARNING_ROOT = PROJECT_ROOT / "models" / "deep-learning"
sys.path.insert(0, str(DEEP_LEARNING_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset_loader import (  # noqa: E402
    BENCHMARK_RF_GRID_SIZE,
    NUM_BANDS,
    benchmark_rf_transform,
    temporal_mean_features,
)
from models.rf_benchmark import benchmark_rf_parameters  # noqa: E402
from model import CropClassifier, LSTMClassifier  # noqa: E402
from utils.early_season import prefix_masks  # noqa: E402
from utils.early_season_refits import (  # noqa: E402
    causal_benchmark_rf_features,
    prefix_length,
)
from utils.evaluate import calculate_metrics, compatible_sequence_input  # noqa: E402


class EvaluationReliabilityTests(unittest.TestCase):
    def test_refit_early_season_prefix_uses_ceiling_and_keeps_one(self):
        self.assertEqual(prefix_length(3, 0.1), 1)
        self.assertEqual(prefix_length(3, 0.5), 2)
        self.assertEqual(prefix_length(10, 1.0), 10)

    def test_refit_rf_prefix_does_not_read_future_acquisitions(self):
        raw = np.empty((4, 17), dtype=object)
        raw[:, :13] = np.array(
            [[1000 + row * 100 + band for band in range(13)] for row in range(4)]
        )
        raw[:, 13:16] = 0
        raw[:, 16] = np.array(
            ["2017-01-10", "2017-02-10", "2017-03-10", "2017-04-10"],
            dtype="datetime64[D]",
        )
        original, _ = causal_benchmark_rf_features(raw, 0.5)
        changed_future = raw.copy()
        changed_future[2:, :13] = 999999
        changed_future[2:, 16] = np.array(
            ["2017-10-10", "2017-11-10"], dtype="datetime64[D]"
        )
        changed, _ = causal_benchmark_rf_features(changed_future, 0.5)
        np.testing.assert_array_equal(original, changed)

    def test_transformer_input_is_limited_to_learned_positions(self):
        model = CropClassifier(13, 9, 3, 8, 2, 1, 0.0)
        batch = torch.ones(2, 4, 13)
        compatible, mask = compatible_sequence_input(model, batch)
        self.assertEqual(tuple(compatible.shape), (2, 3, 13))
        self.assertEqual(tuple(mask.shape), (2, 3))

    def test_temporal_mean_ignores_padding(self):
        batch = torch.tensor([[[1.0, 3.0], [3.0, 5.0], [0.0, 0.0]]])
        result = temporal_mean_features(batch)
        torch.testing.assert_close(result, torch.tensor([[2.0, 4.0]]))

    def test_benchmark_rf_preprocessing_has_paper_feature_count(self):
        raw = np.zeros((3, 17), dtype=np.float64)
        raw[:, :NUM_BANDS] = np.array([1000.0, 9000.0, 3000.0])[:, None]
        raw[:, 15] = [0, 1024, 0]
        raw[:, 16] = np.array(
            ["2017-01-02", "2017-06-01", "2017-12-28"],
            dtype="datetime64[ns]",
        ).astype(np.int64)
        features = benchmark_rf_transform(raw)
        self.assertEqual(features.numel(), BENCHMARK_RF_GRID_SIZE * NUM_BANDS)
        # The cloudy middle observation is excluded, so interpolation stays
        # between the two clear reflectances instead of approaching 0.9.
        self.assertLess(float(features.max()), 0.31)

    def test_benchmark_rf_uses_published_estimator_parameters(self):
        parameters = benchmark_rf_parameters()
        self.assertEqual(parameters["n_estimators"], 500)
        self.assertEqual(parameters["max_depth"], 25)
        self.assertEqual(parameters["max_features"], "sqrt")

    def test_prefix_masks_keep_at_least_one_observation(self):
        batch = torch.tensor(
            [
                [[1.0], [2.0], [3.0], [0.0]],
                [[4.0], [0.0], [0.0], [0.0]],
            ]
        )
        masks, keep = prefix_masks(batch, fractions=(0.1, 0.5, 1.0))
        self.assertEqual(keep.tolist(), [[1, 1], [2, 1], [3, 1]])
        self.assertTrue(torch.all(masks.sum(dim=-1) == keep))

    def test_metrics_keep_classes_absent_from_subset(self):
        metrics, per_class, matrix = calculate_metrics(
            np.array([0, 0, 1]), np.array([0, 1, 1]), ["a", "b", "c"]
        )
        self.assertEqual(metrics["sample_count"], 3)
        self.assertEqual(len(per_class), 3)
        self.assertEqual(matrix.shape, (3, 3))
        self.assertEqual(int(per_class.loc[2, "support"]), 0)

    def test_transformer_prediction_is_padding_invariant(self):
        torch.manual_seed(42)
        model = CropClassifier(
            num_bands=2,
            num_classes=3,
            max_seq_len=5,
            n_embed=4,
            num_heads=2,
            num_layers=1,
            dropout=0.0,
        ).eval()
        original = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        padded = torch.tensor(
            [[[1.0, 2.0], [3.0, 4.0], [0.0, 0.0], [0.0, 0.0]]]
        )
        with torch.inference_mode():
            first = model(original, torch.tensor([[1.0, 1.0]]))
            second = model(padded, torch.tensor([[1.0, 1.0, 0.0, 0.0]]))
        torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-6)

    def test_lstm_prediction_is_padding_invariant(self):
        torch.manual_seed(42)
        model = LSTMClassifier(
            num_bands=2,
            num_classes=3,
            hidden_size=4,
            num_layers=2,
            dropout=0.0,
            bidirectional=True,
        ).eval()
        original = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        padded = torch.tensor(
            [[[1.0, 2.0], [3.0, 4.0], [0.0, 0.0], [0.0, 0.0]]]
        )
        with torch.inference_mode():
            first = model(original, torch.tensor([[1.0, 1.0]]))
            second = model(padded, torch.tensor([[1.0, 1.0, 0.0, 0.0]]))
        torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
