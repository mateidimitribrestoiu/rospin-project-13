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

from data.dataset_loader import temporal_mean_features  # noqa: E402
from model import CropClassifier, LSTMClassifier  # noqa: E402
from utils.early_season import prefix_masks  # noqa: E402
from utils.evaluate import calculate_metrics, compatible_sequence_input  # noqa: E402


class EvaluationReliabilityTests(unittest.TestCase):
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
