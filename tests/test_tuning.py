"""检查参数搜索的边界、返回值和验证集使用。"""

import unittest

import numpy as np
import torch

from tsbox import SEARCHES, demo_data, prepare, run, tune


class TuningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_searches(self):
        d = prepare(demo_data(200), seq_len=12, pred_len=3, stride=3)
        for method in SEARCHES:
            with self.subTest(method=method):
                params, log = tune(
                    "Ridge", d, {"alpha": (0.01, 3.0)}, method=method, population=3, rounds=3
                )
                self.assertEqual(len(log), 9)
                self.assertAlmostEqual(params["alpha"], log.loc[log.val_mae.idxmin(), "alpha"])
                self.assertTrue((np.diff(log.best_mae) <= 0).all())
                self.assertTrue(log.alpha.between(0.01, 3.0).all())

    def test_test_set_is_unused(self):
        d = prepare(demo_data(200), seq_len=12, pred_len=3, stride=3)
        args = dict(bounds={"min_samples_leaf": (1, 6)}, population=3, rounds=2)
        first = tune("DecisionTree", d, **args)
        d.test.x.fill_(float("nan"))
        d.test.y.fill_(float("nan"))
        second = tune("DecisionTree", d, **args)
        np.testing.assert_allclose(first[1], second[1])

    def test_two_parameter_bounds_and_reproducibility(self):
        d = prepare(demo_data(200), seq_len=12, pred_len=2, stride=4)
        for method in SEARCHES:
            with self.subTest(method=method):
                options = dict(method=method, population=4, rounds=4, seed=77)
                params = {"max_depth": (1, 5), "min_samples_leaf": (1, 4)}
                best, trace = tune("DecisionTree", d, params, **options)
                second, check = tune("DecisionTree", d, params, **options)
                self.assertEqual(len(trace), 16)
                self.assertEqual(best, second)
                np.testing.assert_allclose(trace, check)
                for key, (a, b) in params.items():
                    self.assertTrue(trace[key].between(a, b).all())

    def test_neural(self):
        df = demo_data(180)
        d = prepare(df, seq_len=24, pred_len=3)
        best, log = tune(
            "GRU+SE", d, {"width": (8, 16), "lr": (0.001, 0.01)}, population=3, rounds=2, epochs=1
        )
        self.assertEqual(best["width"] % 4, 0)
        result = run(df, "GRU+SE", seq_len=24, pred_len=3, epochs=1, **best)
        self.assertFalse(result.failures)
