"""检查训练、融合权重、独立种子、校准与结果导出。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from tsbox import Results, demo_data, run


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_prediction_and_export(self):
        data = demo_data(300)
        result = run(data, ["Naive", "Ridge", "GRU+RevIN+SE"], seq_len=24, pred_len=4, epochs=2)
        self.assertFalse(result.failures)
        self.assertEqual(result.future.shape, (4, 5))
        self.assertEqual(len(result.by_step), 12)
        self.assertAlmostEqual(result.future["Naive"].iloc[0], data.demand.iloc[-1], places=4)
        self.assertEqual(len(result.detail), 4 * len(result.truth))
        np.testing.assert_allclose(result.truth[0], data.demand.iloc[240:244], atol=1e-4)
        with tempfile.TemporaryDirectory() as tmp:
            folder = result.save(Path(tmp) / "中文路径", plots="none")
            copy = Results.load(folder)
            np.testing.assert_allclose(copy.scores, result.scores, atol=1e-7)
            np.testing.assert_allclose(copy.intervals, result.intervals, atol=1e-7)
            with self.assertRaises(FileExistsError):
                result.save(folder)

    def test_masks_and_contributions(self):
        result = run(
            demo_data(250), ["Naive", "DLinear"], seq_len=16, pred_len=3, explain=4, lead=2, epochs=1
        )
        self.assertFalse(result.failures)
        for name, df in result.explanations.items():
            contributions = df.filter(regex=r"^(lag|feature):")
            np.testing.assert_allclose(df.baseline + contributions.sum(1), df.prediction, atol=1e-5)
            np.testing.assert_allclose(df.prediction, result.predictions[name][df.window, 1], atol=1e-5)
            if name == "Naive":
                np.testing.assert_allclose(contributions.drop(columns="lag:1"), 0)

    def test_blend_weights(self):
        df = demo_data(240)
        result = run(df, ["MLP", "RandomForest", "MLP-RF"], seq_len=24, pred_len=3, epochs=1)
        weights = result.settings["blend_weights"]["MLP-RF"]
        a, b = np.asarray(weights["MLP"]), np.asarray(weights["RandomForest"])
        np.testing.assert_allclose(a + b, 1)
        self.assertTrue(np.all((a >= 0) & (a <= 1)))
        p = result.predictions
        np.testing.assert_allclose(p["MLP-RF"], a * p["MLP"] + b * p["RandomForest"], atol=1e-5)

    def test_independent_seeds_and_calibration(self):
        df = demo_data(256)
        args = dict(seq_len=24, pred_len=3, epochs=2, seed=13)
        ref = run(df, "LSTM", **args)
        df.iloc[ref.settings["split"][1] :, -1] *= 2
        changed = run(df, ["DLinear", "LSTM"], **args)
        np.testing.assert_allclose(ref.predictions["LSTM"][0], changed.predictions["LSTM"][0])
        np.testing.assert_allclose(ref.widths["LSTM"], changed.widths["LSTM"])
