"""检查分类输入排列、标签编码、可用分类器的分数和图表。"""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tsbox.classification import CLASSIFIERS, classify, prepare_classification


class ClassificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_presplit_and_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "signals.npz"
            x = np.arange(72, dtype=np.float32).reshape(6, 2, 6)
            labels = np.array(["ok", "fail"] * 3)
            kwargs = dict(
                X_train=x, y_train=labels, X_val=x + 1, y_val=labels, X_test=x + 5000, y_test=labels
            )
            np.savez(path, **kwargs)
            d = prepare_classification(path, layout="NCT", max_timepoints=5)
            self.assertEqual(list(d.classes), ["fail", "ok"])
            self.assertEqual(d.test.x.shape, (6, 5, 2))
            z = d.standardized()
            self.assertAlmostEqual(z.train.x.mean().item(), 0, places=5)
            self.assertGreater(z.test.x.min().item(), 100)
            kwargs["y_test"] = np.array(["unknown"] * 6)
            np.savez(path, **kwargs)
            with self.assertRaisesRegex(ValueError, "类别"):
                prepare_classification(path, layout="NCT")

    def test_all_classifiers(self):
        extra = {
            "Stats-XGB": "xgboost",
            "Flat-XGB": "xgboost",
            "Stats-LGBM": "lightgbm",
            "Flat-LGBM": "lightgbm",
            "MiniRocket": "aeon",
            "MultiRocketHydra": "aeon",
        }
        names = [
            name for name in CLASSIFIERS if name not in extra or importlib.util.find_spec(extra[name])
        ]
        d = prepare_classification("demo", limit_per_class=4, max_timepoints=33)
        result = classify(d, names, epochs=1, width=8, batch_size=4)
        self.assertEqual(list(result.scores.index), names)
        self.assertTrue(result.scores.apply(lambda s: s.between(0, 1).all()).all())
        with tempfile.TemporaryDirectory() as tmp:
            result.save(tmp, plots=False)
            predictions = pd.read_csv(Path(tmp) / "predictions.csv")
            self.assertEqual(len(predictions), len(d.test.y))
            self.assertTrue((Path(tmp) / "metrics.csv").is_file())

    def test_classification_charts(self):
        from tsbox.plots import plot_classification_radar, plot_samples, plot_spectrum

        data = prepare_classification("demo", limit_per_class=4)
        r = classify(data, ["Dummy", "Stats-RF"])
        self.assertTrue({"macro_precision", "macro_recall"}.issubset(r.scores.columns))
        self.assertEqual(len(plot_samples(data).axes), len(data.classes))
        self.assertEqual(len(plot_spectrum(data).axes[0].lines), len(data.classes))
        self.assertEqual(plot_classification_radar(r.scores).axes[0].name, "polar")
        with tempfile.TemporaryDirectory() as tmp:
            r.save(tmp)
            self.assertTrue((Path(tmp) / "classification_radar.png").is_file())
            with self.assertRaises(FileExistsError):
                r.save(tmp)

    def test_aliases_and_repeatability(self):
        d = prepare_classification("demo", limit_per_class=3)
        one = classify(d, ["cnn_lstm", "dummy"], epochs=2, width=8)
        two = classify(d, ["CNN1D-LSTM"], epochs=2, width=8)
        np.testing.assert_array_equal(one.predictions["CNN1D-LSTM"], two.predictions["CNN1D-LSTM"])
        with tempfile.TemporaryDirectory() as tmp:
            two.save(tmp)
            self.assertTrue((Path(tmp) / "confusion_CNN1D-LSTM.png").is_file())
