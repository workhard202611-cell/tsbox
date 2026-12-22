"""检查统计基线公式、单步与多步回归器和点预测及区间指标。"""

import importlib.util
import unittest

import numpy as np
import torch

from tsbox.catalog import CLASSICAL
from tsbox.classical import fit_classical
from tsbox.data import demo_data, prepare
from tsbox.metrics import QuantileLoss, interval_metrics, point_metrics


class ClassicalTests(unittest.TestCase):
    def test_classical_models(self):
        for h in (1, 5):
            data = prepare(demo_data(240), seq_len=24, pred_len=h, stride=2)
            for name in CLASSICAL:
                with self.subTest(name=name, horizon=h):
                    extra = {
                        "Stats-LGBM": "lightgbm",
                        "Stats-XGB": "xgboost",
                        "LightGBM": "lightgbm",
                        "XGBoost": "xgboost",
                        "MiniRocket": "aeon",
                        "MultiRocketHydra": "aeon",
                    }
                    if name in extra and not importlib.util.find_spec(extra[name]):
                        self.skipTest("需安装可选依赖 .[full]")
                    reg = fit_classical(name, data.train.x, data.train.y, train_series=data.train_series)
                    pred = reg.predict(data.test.x)
                    self.assertEqual(pred.shape, data.test.y.shape)
                    self.assertTrue(np.isfinite(pred).all())
                    np.testing.assert_allclose(pred[:1], reg.predict(data.test.x[:1]), atol=1e-4)

    def test_baselines(self):
        x = np.arange(6).reshape(1, 6, 1)
        y = np.ones((1, 4))
        for name, expected in {
            "Naive": [5] * 4,
            "SeasonalNaive": [3, 4, 5, 3],
            "Drift": [6, 7, 8, 9],
            "Mean": [2.5] * 4,
        }.items():
            result = fit_classical(name, x, y, period=3).predict(x)
            np.testing.assert_allclose(result, [expected])

    def test_scores(self):
        metrics = point_metrics([0, 1, 2], [0, 3, 0])
        self.assertEqual(metrics["MAE"], 4 / 3)
        self.assertEqual(metrics["MAPE_pct"], 150)
        self.assertEqual(metrics["R2"], -3)
        self.assertTrue(np.isnan(point_metrics([0], [0])["R2"]))
        result = interval_metrics([1, 2, 3], [0, 1, 1], [2, 3, 2])
        self.assertAlmostEqual(result["PICP"], 2 / 3)
        self.assertAlmostEqual(result["PINAW"], 5 / 6)
        self.assertAlmostEqual(result["AIS"], 5 / 3)
        y = torch.tensor([1.0, -2.0])
        self.assertAlmostEqual(QuantileLoss(0.75)(torch.zeros_like(y), y).item(), 0.625)
