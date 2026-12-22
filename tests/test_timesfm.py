"""检查本地权重路径、多变量与协变量的形状和分位数导出，推理使用替身。"""

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tsbox import MODELS, Results, demo_data, run
from tsbox.catalog import parse_model
from tsbox.models.pretrained.timesfm import TimesFM


class TimesFMTests(unittest.TestCase):
    def test_local_only(self):
        self.assertNotIn("TimesFM", MODELS)
        self.assertEqual(parse_model("timesfm3"), ("TimesFM", []))
        with self.assertRaises(ValueError):
            parse_model("TimesFM+TCN")
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(ValueError, "model.safetensors"),
        ):
            TimesFM(4, checkpoint=directory)

    def test_history_only_quantiles_and_csv(self):
        calls = []

        class FakeEvaluator:
            def predict_batch(self, contexts, *, horizon, past_only_covariates, **kwargs):
                calls.append((contexts, past_only_covariates))
                for series in contexts:
                    center = np.repeat(series[-1], horizon)
                    yield SimpleNamespace(forecast=center, quantiles=center[:, None] + np.arange(-4, 5))

        with patch("tsbox.models.pretrained.timesfm._load", return_value=FakeEvaluator()):
            r = run(demo_data(144), ["Naive", "TimesFM"], seq_len=16, pred_len=3, stride=3)
            self.assertFalse(r.failures)
            np.testing.assert_allclose(r.predictions["Naive"], r.predictions["TimesFM"])
            self.assertEqual(calls[0][0][0].shape, (16,))
            self.assertEqual(calls[0][1][0].shape, (2, 16))
            self.assertTrue(r.training.empty)
            with tempfile.TemporaryDirectory() as tmp:
                rr = Results.load(r.save(tmp, plots="none"))
                np.testing.assert_allclose(rr.quantiles["p50"], rr.future["TimesFM"])
                self.assertEqual(len(rr.quantiles), 3)
                self.assertEqual(len(rr.settings["timesfm_history"]), 16)
            TimesFM(4).predict(np.ones((1, 12, 1)))
            self.assertIsNone(calls[-1][1])

    def test_explicit_schedule(self):
        class Evaluator:
            def predict_batch(self, contexts, **kwargs):
                self.inputs = (contexts, kwargs)
                for series in contexts:
                    yield SimpleNamespace(quantiles=np.zeros((len(series), 4, 9)))

        evaluator = Evaluator()
        with patch("tsbox.models.pretrained.timesfm._load", return_value=evaluator):
            model = TimesFM(4)
        x = np.arange(2 * 12 * 3).reshape(2, 12, 3)
        calendar = np.arange(2 * 16 * 2).reshape(2, 16, 2)
        q = model.predict_quantiles(x, targets=2, known_covariates=calendar)
        self.assertEqual(q.shape, (2, 2, 4, 9))
        contexts, options = evaluator.inputs
        np.testing.assert_array_equal(contexts[1], x[1, :, -2:].T)
        np.testing.assert_array_equal(options["past_only_covariates"][1], x[1, :, :1].T)
        np.testing.assert_array_equal(options["past_future_covariates"][1], calendar[1].T)
        with self.assertRaisesRegex(ValueError, r"T\+H"):
            model.predict_quantiles(x, known_covariates=calendar[:, :12])
