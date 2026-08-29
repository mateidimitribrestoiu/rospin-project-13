"""Checks for the day-of-year temporal encoder and (later) the S1/S2 fusion model.

Run with either:

    python -m unittest tests/test_temporal_and_fusion.py -v
    python -m pytest -q tests/test_temporal_and_fusion.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEEP_LEARNING_ROOT = PROJECT_ROOT / "models" / "deep-learning"
sys.path.insert(0, str(DEEP_LEARNING_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from model.temporal_encoding import DateEmbedding, MAX_DOY  # noqa: E402
from model.temporal_encoder import TemporalEncoder  # noqa: E402
from model.temporal_classifier import TemporalCropClassifier  # noqa: E402


class DateEmbeddingTests(unittest.TestCase):
    def test_learned_shape_and_padding_is_zero(self):
        emb = DateEmbedding(n_embed=8, mode="learned")
        doy = torch.tensor([[1, 200, 0, 0]])
        out = emb(doy)
        self.assertEqual(tuple(out.shape), (1, 4, 8))
        torch.testing.assert_close(out[0, 2], torch.zeros(8))
        torch.testing.assert_close(out[0, 3], torch.zeros(8))

    def test_sinusoidal_shape_padding_and_determinism(self):
        emb = DateEmbedding(n_embed=16, mode="sinusoidal")
        doy = torch.tensor([[0, 1, 183, 366]])
        first = emb(doy)
        second = emb(doy)
        self.assertEqual(tuple(first.shape), (1, 4, 16))
        torch.testing.assert_close(first[0, 0], torch.zeros(16))
        torch.testing.assert_close(first, second)

    def test_out_of_range_doy_is_clamped(self):
        emb = DateEmbedding(n_embed=8, mode="learned")
        out = emb(torch.tensor([[MAX_DOY + 50]]))
        self.assertEqual(tuple(out.shape), (1, 1, 8))


class TemporalEncoderTests(unittest.TestCase):
    def _model(self, **overrides):
        params = dict(
            num_bands=4, n_embed=16, num_heads=4, num_layers=2, dropout=0.0
        )
        params.update(overrides)
        return TemporalEncoder(**params)

    def test_forward_pools_to_one_vector_per_parcel(self):
        encoder = self._model().eval()
        x = torch.randn(3, 7, 4)
        doy = torch.randint(1, MAX_DOY + 1, (3, 7))
        pooled = encoder(x, doy)
        self.assertEqual(tuple(pooled.shape), (3, 16))

    def test_prediction_is_invariant_to_zero_padding(self):
        torch.manual_seed(0)
        clf = TemporalCropClassifier(
            num_bands=2, num_classes=3, n_embed=8, num_heads=2,
            num_layers=1, dropout=0.0,
        ).eval()
        x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
        doy = torch.tensor([[10, 40]])
        x_padded = torch.cat([x, torch.zeros(1, 3, 2)], dim=1)
        doy_padded = torch.cat([doy, torch.zeros(1, 3, dtype=torch.long)], dim=1)
        with torch.inference_mode():
            base = clf(x, doy)
            padded = clf(x_padded, doy_padded)
        torch.testing.assert_close(base, padded, rtol=1e-4, atol=1e-4)

    def test_classifier_logits_shape(self):
        clf = TemporalCropClassifier(
            num_bands=13, num_classes=9, n_embed=32, num_heads=4,
            num_layers=2, dropout=0.0,
        ).eval()
        x = torch.randn(5, 12, 13)
        doy = torch.randint(1, MAX_DOY + 1, (5, 12))
        self.assertEqual(tuple(clf(x, doy).shape), (5, 9))


class DayOfYearConversionTests(unittest.TestCase):
    def test_known_dates_map_to_expected_day_of_year(self):
        from data.dataset_loader import day_of_year_from_doa

        doa = np.array(
            [
                np.datetime64("2017-01-01", "ns"),
                np.datetime64("2017-07-02", "ns"),
                np.datetime64("2017-12-31", "ns"),
            ]
        ).astype("int64")
        doy = day_of_year_from_doa(doa)
        self.assertEqual(doy.tolist(), [1, 183, 365])


class CollateWithDoyTests(unittest.TestCase):
    def test_reflectance_and_doy_are_padded_consistently(self):
        from data.dataset_loader import collate_with_doy

        short = (torch.ones(2, 13), torch.tensor([10, 40]))
        long = (torch.ones(4, 13), torch.tensor([5, 12, 60, 90]))
        batch = [(short, 3, "p0"), (long, 1, "p1")]

        x, doy, y, ids = collate_with_doy(batch)

        self.assertEqual(tuple(x.shape), (2, 4, 13))
        self.assertEqual(tuple(doy.shape), (2, 4))
        self.assertEqual(y.tolist(), [3, 1])
        self.assertEqual(ids, ["p0", "p1"])
        # the shorter parcel is padded with zeros in both tensors
        self.assertTrue(torch.equal(x[0, 2:], torch.zeros(2, 13)))
        self.assertEqual(doy[0, 2:].tolist(), [0, 0])
        self.assertEqual(doy.dtype, torch.long)


if __name__ == "__main__":
    unittest.main()
