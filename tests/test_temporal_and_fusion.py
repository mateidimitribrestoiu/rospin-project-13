"""Checks for the day-of-year temporal encoder and (later) the S1/S2 fusion model.

Run with either:

    python -m unittest tests/test_temporal_and_fusion.py -v
    python -m pytest -q tests/test_temporal_and_fusion.py
"""

import sys
import tempfile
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
from model.fusion_classifier import DualBranchCropClassifier, S1_BANDS  # noqa: E402
from stretch_goal.blend_s1_s2 import load_pair, sweep  # noqa: E402
from stretch_goal.stack_s1_s2 import stacking_features  # noqa: E402
from stretch_goal.early_season_fusion import (  # noqa: E402
    padded_prefix_batch,
    stacker_probabilities,
)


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

    def test_fully_padded_row_has_finite_backward_gradients(self):
        encoder = self._model()
        x = torch.randn(2, 4, 4)
        doy = torch.tensor([[10, 20, 30, 40], [0, 0, 0, 0]])
        pooled = encoder(x, doy)
        self.assertTrue(torch.isfinite(pooled).all())
        torch.testing.assert_close(pooled[1], torch.zeros_like(pooled[1]))
        pooled.sum().backward()
        for parameter in encoder.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())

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


class FusionClassifierTests(unittest.TestCase):
    def _model(self, fusion="concat", **overrides):
        params = dict(
            num_classes=9, n_embed=16, num_heads=4, num_layers=2,
            s2_bands=13, s1_bands=S1_BANDS, dropout=0.0, fusion=fusion,
        )
        params.update(overrides)
        return DualBranchCropClassifier(**params)

    def _s2(self, batch=4, steps=10):
        x = torch.randn(batch, steps, 13)
        doy = torch.randint(1, MAX_DOY + 1, (batch, steps))
        return x, doy

    def _s1(self, batch=4, steps=7):
        x = torch.randn(batch, steps, S1_BANDS)
        doy = torch.randint(1, MAX_DOY + 1, (batch, steps))
        return x, doy

    def test_logits_shape_with_and_without_s1(self):
        for fusion in ("concat", "gated"):
            model = self._model(fusion).eval()
            s2_x, s2_doy = self._s2()
            s1_x, s1_doy = self._s1()
            with torch.inference_mode():
                self.assertEqual(tuple(model(s2_x, s2_doy).shape), (4, 9))
                self.assertEqual(
                    tuple(model(s2_x, s2_doy, None, s1_x, s1_doy).shape), (4, 9)
                )

    def test_s2_only_equals_zeroed_s1(self):
        for fusion in ("concat", "gated"):
            torch.manual_seed(0)
            model = self._model(fusion).eval()
            s2_x, s2_doy = self._s2()
            s1_zero_x = torch.zeros(4, 5, S1_BANDS)
            s1_zero_doy = torch.zeros(4, 5, dtype=torch.long)
            with torch.inference_mode():
                omitted = model(s2_x, s2_doy)
                empty_s1 = model(s2_x, s2_doy, None, s1_zero_x, s1_zero_doy)
            torch.testing.assert_close(omitted, empty_s1, rtol=1e-5, atol=1e-5)

    def test_modality_dropout_is_inactive_in_eval(self):
        torch.manual_seed(0)
        model = self._model(modality_dropout=0.9).eval()
        s2_x, s2_doy = self._s2()
        s1_x, s1_doy = self._s1()
        with torch.inference_mode():
            first = model(s2_x, s2_doy, None, s1_x, s1_doy)
            second = model(s2_x, s2_doy, None, s1_x, s1_doy)
        torch.testing.assert_close(first, second)

    def test_prediction_is_invariant_to_zero_padding(self):
        torch.manual_seed(0)
        model = self._model("gated").eval()
        s2_x = torch.tensor([[[1.0] * 13, [2.0] * 13]])
        s2_doy = torch.tensor([[10, 40]])
        s1_x = torch.tensor([[[0.5] * S1_BANDS, [0.7] * S1_BANDS]])
        s1_doy = torch.tensor([[15, 45]])
        s2_pad_x = torch.cat([s2_x, torch.zeros(1, 3, 13)], dim=1)
        s2_pad_doy = torch.cat([s2_doy, torch.zeros(1, 3, dtype=torch.long)], dim=1)
        s1_pad_x = torch.cat([s1_x, torch.zeros(1, 2, S1_BANDS)], dim=1)
        s1_pad_doy = torch.cat([s1_doy, torch.zeros(1, 2, dtype=torch.long)], dim=1)
        with torch.inference_mode():
            base = model(s2_x, s2_doy, None, s1_x, s1_doy)
            padded = model(s2_pad_x, s2_pad_doy, None, s1_pad_x, s1_pad_doy)
        torch.testing.assert_close(base, padded, rtol=1e-4, atol=1e-4)

    def test_overfits_a_small_synthetic_batch(self):
        torch.manual_seed(0)
        model = self._model("concat", n_embed=32, dropout=0.0).train()
        s2_x = torch.randn(16, 12, 13)
        s2_doy = torch.randint(1, MAX_DOY + 1, (16, 12))
        s1_x = torch.randn(16, 9, S1_BANDS)
        s1_doy = torch.randint(1, MAX_DOY + 1, (16, 9))
        y = torch.randint(0, 9, (16,))
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)
        loss_fn = torch.nn.CrossEntropyLoss()
        first = None
        for _ in range(200):
            opt.zero_grad()
            loss = loss_fn(model(s2_x, s2_doy, None, s1_x, s1_doy), y)
            loss.backward()
            opt.step()
            if first is None:
                first = loss.item()
        model.eval()
        with torch.inference_mode():
            acc = (model(s2_x, s2_doy, None, s1_x, s1_doy).argmax(-1) == y).float().mean()
        self.assertLess(loss.item(), first)
        self.assertGreaterEqual(acc.item(), 0.9)


class FusionDataTests(unittest.TestCase):
    def test_collate_fusion_pads_both_streams_independently(self):
        from data.s1_loader import collate_fusion

        sample_a = (
            (torch.ones(2, 13), torch.tensor([10, 40])),
            (torch.ones(5, S1_BANDS), torch.tensor([3, 9, 20, 33, 51])),
            2,
            "p0",
        )
        sample_b = (
            (torch.ones(4, 13), torch.tensor([5, 12, 60, 90])),
            (torch.ones(1, S1_BANDS), torch.tensor([7])),
            1,
            "p1",
        )
        s2_x, s2_doy, s1_x, s1_doy, y, ids = collate_fusion([sample_a, sample_b])

        self.assertEqual(tuple(s2_x.shape), (2, 4, 13))
        self.assertEqual(tuple(s2_doy.shape), (2, 4))
        self.assertEqual(tuple(s1_x.shape), (2, 5, S1_BANDS))
        self.assertEqual(tuple(s1_doy.shape), (2, 5))
        self.assertEqual(y.tolist(), [2, 1])
        self.assertEqual(ids, ["p0", "p1"])
        self.assertEqual(s2_doy[0, 2:].tolist(), [0, 0])
        self.assertEqual(s1_doy[1, 1:].tolist(), [0, 0, 0, 0])
        self.assertEqual(s1_doy.dtype, torch.long)

    def test_placeholder_s1_source_pools_to_nothing(self):
        import warnings as _warnings

        from data.s1_loader import PlaceholderS1Dataset

        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            source = PlaceholderS1Dataset(seq_len=3)
        s1_x, s1_doy = source.get("any-parcel")
        self.assertEqual(tuple(s1_x.shape), (3, S1_BANDS))
        self.assertTrue(torch.equal(s1_x, torch.zeros(3, S1_BANDS)))
        self.assertEqual(s1_doy.tolist(), [0, 0, 0])

    def test_synthetic_s1_source_is_deterministic_per_id(self):
        from data.s1_loader import SyntheticS1Dataset

        source = SyntheticS1Dataset()
        first_x, first_doy = source.get("parcel-42")
        again_x, again_doy = source.get("parcel-42")
        other_x, _ = source.get("parcel-99")
        torch.testing.assert_close(first_x, again_x)
        torch.testing.assert_close(first_doy, again_doy)
        self.assertEqual(first_x.shape[1], S1_BANDS)
        self.assertFalse(
            first_x.shape == other_x.shape and torch.equal(first_x, other_x)
        )


class ProbabilityBlendTests(unittest.TestCase):
    def _write_dump(self, path, ids, probs, labels=None, classes=None):
        labels = np.array(labels if labels is not None else [0, 1])
        classes = np.array(classes if classes is not None else ["a", "b"])
        np.savez_compressed(
            path,
            ids=np.array(ids),
            y_true=labels,
            probs=np.array(probs, dtype=np.float32),
            class_names=classes,
        )

    def test_load_pair_aligns_and_returns_real_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            s2_path = Path(directory) / "s2.npz"
            s1_path = Path(directory) / "s1.npz"
            self._write_dump(s2_path, [20, 10], [[0.2, 0.8], [0.9, 0.1]], [1, 0])
            self._write_dump(s1_path, [10, 20], [[0.8, 0.2], [0.1, 0.9]], [0, 1])

            ids, p_s2, p_s1, labels, classes = load_pair(s2_path, s1_path, "test")

            self.assertEqual(ids.tolist(), [10, 20])
            self.assertEqual(labels.tolist(), [0, 1])
            self.assertEqual(classes, ["a", "b"])
            np.testing.assert_allclose(p_s2, [[0.9, 0.1], [0.2, 0.8]])
            np.testing.assert_allclose(p_s1, [[0.8, 0.2], [0.1, 0.9]])

    def test_load_pair_rejects_partial_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            s2_path = Path(directory) / "s2.npz"
            s1_path = Path(directory) / "s1.npz"
            self._write_dump(s2_path, [10, 20], [[0.9, 0.1], [0.2, 0.8]])
            self._write_dump(s1_path, [10, 30], [[0.8, 0.2], [0.1, 0.9]])
            with self.assertRaisesRegex(ValueError, "incomplete sensor coverage"):
                load_pair(s2_path, s1_path, "test")

    def test_sweep_always_includes_both_single_sensor_endpoints(self):
        probs = np.array([[0.8, 0.2], [0.1, 0.9]])
        rows = sweep(probs, probs, np.array([0, 1]), step=0.3)
        self.assertEqual(rows[0]["alpha"], 0.0)
        self.assertEqual(rows[-1]["alpha"], 1.0)

    def test_stacking_features_are_finite_and_offset_centered(self):
        s2 = np.array([[1.0, 0.0], [0.7, 0.3]], dtype=np.float32)
        s1 = np.array([[0.2, 0.8], [0.0, 1.0]], dtype=np.float32)
        features = stacking_features(s2, s1)
        self.assertEqual(features.shape, (2, 4))
        self.assertTrue(np.isfinite(features).all())
        np.testing.assert_allclose(features[:, :2].mean(axis=1), 0.0, atol=1e-6)
        np.testing.assert_allclose(features[:, 2:].mean(axis=1), 0.0, atol=1e-6)

    def test_early_season_prefix_masks_future_s1_observations(self):
        x = torch.tensor([
            [[1.0, 2.0], [3.0, 4.0], [50.0, 60.0], [70.0, 80.0]],
            [[5.0, 6.0], [90.0, 100.0], [0.0, 0.0], [0.0, 0.0]],
        ])
        doy = torch.tensor([[10, 20, 30, 40], [15, 25, 0, 0]])
        prefix_x, prefix_doy, mask = padded_prefix_batch(x, doy, 0.5)
        self.assertEqual(tuple(prefix_x.shape), (2, 2, 2))
        self.assertEqual(prefix_doy.tolist(), [[10, 20], [15, 0]])
        self.assertEqual(mask.tolist(), [[1.0, 1.0], [1.0, 0.0]])
        self.assertEqual(prefix_x[1, 1].tolist(), [0.0, 0.0])

    def test_saved_stacker_math_returns_normalized_class_probabilities(self):
        s2 = np.array([[0.8, 0.2], [0.4, 0.6]], dtype=np.float32)
        s1 = np.array([[0.7, 0.3], [0.1, 0.9]], dtype=np.float32)
        configuration = {
            "scaler_mean": [0.0, 0.0, 0.0, 0.0],
            "scaler_scale": [1.0, 1.0, 1.0, 1.0],
            "coefficients": [[1.0, -1.0, 1.0, -1.0],
                             [-1.0, 1.0, -1.0, 1.0]],
            "intercept": [0.0, 0.0],
            "classes": [0, 1],
        }
        probabilities, classes = stacker_probabilities(s2, s1, configuration)
        self.assertEqual(probabilities.shape, (2, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        self.assertEqual(classes.tolist(), [0, 1])
        self.assertEqual(probabilities.argmax(axis=1).tolist(), [0, 1])


def test_fixed_epoch_s1_refit_runs_without_validation(tmp_path, monkeypatch):
    region_path = tmp_path / "s1_frh01.npz"
    np.savez_compressed(
        region_path,
        ids=np.array([101, 102]),
        classids=np.array([0, 1]),
        offsets=np.array([0, 2, 4]),
        doy=np.array([10, 30, 20, 40]),
        vv=np.array([-12.0, -11.0, -14.0, -13.0], dtype=np.float32),
        vh=np.array([-19.0, -18.0, -21.0, -20.0], dtype=np.float32),
    )
    output = tmp_path / "final.pt"
    from train_temporal import main as train_temporal_main

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_temporal.py", "--final-refit", "--modality", "s1",
            "--data-root", str(tmp_path), "--train-regions", "frh01",
            "--epochs", "1", "--batch-size", "2", "--n-embed", "8",
            "--num-heads", "2", "--num-layers", "1", "--no-class-weights",
            "--output", str(output),
        ],
    )
    train_temporal_main()
    checkpoint = torch.load(output, map_location="cpu")
    self_metadata = checkpoint["metadata"]
    assert self_metadata["validation_region"] is None
    assert self_metadata["train_regions"] == ["frh01"]
    assert self_metadata["fixed_epochs"] == 1


if __name__ == "__main__":
    unittest.main()
