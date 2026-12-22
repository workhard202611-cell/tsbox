"""检查历史窗口解释、局部线性近似与部分依赖接口。"""

import unittest
from io import BytesIO

import numpy as np
import torch

from tsbox import demo_data, fit_model, lime, partial_dependence, predict, prepare, run
from tsbox.plots import plot_lime, plot_pdp


class ExplanationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data = prepare(demo_data(224), seq_len=24, pred_len=4)

    def test_fitted_model_and_run_agree(self):
        for name in ("DLinear", "Ridge", "GRU+SE", "MLP-RF"):
            with self.subTest(name=name):
                model, history = fit_model(name, self.data, epochs=1)
                result = run(demo_data(224), (s for s in [name]), seq_len=24, pred_len=4, epochs=1)
                p = self.data.restore(predict(model, self.data.test.x))
                np.testing.assert_allclose(p, result.predictions[name])
                self.assertEqual(len(history), len(result.training))

    def test_naive_uses_last_target_only(self):
        model, _ = fit_model("Naive", self.data)
        local = lime(model, self.data, window=2, lead=3, samples=256, segments=6)
        self.assertEqual(local.iloc[0]["group"], "demand [1-4]")
        self.assertGreater(local.local_r2.iloc[0], 0.999)
        self.assertLess(local.effect.iloc[1:].abs().max(), 0.001)
        pdp = partial_dependence(model, self.data, "demand", lag=1, lead=3)
        np.testing.assert_allclose(pdp.value, pdp.prediction, atol=1e-5)
        flat = partial_dependence(model, self.data, "wind")
        self.assertAlmostEqual(np.ptp(flat.prediction), 0)
        for figure in (plot_lime(local, "Naive"), plot_pdp(pdp, "Naive")):
            buf = BytesIO()
            figure.savefig(buf, format="png", dpi=80)
            self.assertGreater(buf.tell(), 1000)
            figure.clear()

    def test_invalid(self):
        model, _ = fit_model("Ridge", self.data)
        with self.assertRaises(ValueError):
            lime(model, self.data, window=-1)
        with self.assertRaises(ValueError):
            partial_dependence(model, self.data, "bad_column")
        with self.assertRaises(ValueError):
            partial_dependence(model, self.data, lag=0)
