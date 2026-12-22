"""小规模全目录检查，安装完整依赖后可覆盖所有入口。"""

import importlib.util
import tempfile
import unittest

import numpy as np
import torch

from tsbox import BLOCKS, MODELS, Results, demo_data, run


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_complete_catalog(self):
        optional = {"Reformer": "reformer_pytorch", "LightGBM": "lightgbm", "XGBoost": "xgboost"}
        optional.update(
            {
                "MLP-XGB": "xgboost",
                "LSTM-XGB": "xgboost",
                "Stats-LGBM": "lightgbm",
                "Stats-XGB": "xgboost",
                "MiniRocket": "aeon",
                "MultiRocketHydra": "aeon",
            }
        )
        models = [n for n in MODELS if n not in optional or importlib.util.find_spec(optional[n])]
        result = run(
            demo_data(336), models, seq_len=96, pred_len=8, stride=4, epochs=1, batch_size=12, width=32
        )
        self.assertEqual(result.failures, {})
        self.assertEqual(list(result.predictions), models)
        self.assertTrue(np.isfinite(result.scores.MAE).all())
        self.assertTrue(np.isfinite(result.future[models].to_numpy()).all())
        with tempfile.TemporaryDirectory() as tmp:
            restored = Results.load(result.save(tmp, plots="none"))
            np.testing.assert_allclose(restored.scores, result.scores, atol=1e-6)
            self.assertEqual(len(restored.by_step), len(models) * 8)

    def test_plug_into_gru(self):
        models = [
            "GRU+" + block
            for block in BLOCKS
            if block != "LSH" or importlib.util.find_spec("reformer_pytorch")
        ]
        result = run(
            demo_data(196), models, seq_len=24, pred_len=3, stride=4, epochs=1, batch_size=16, width=16
        )
        self.assertEqual(result.failures, {})
        self.assertEqual(list(result.predictions), models)

    def test_zero_labels_not_rounded(self):
        x = np.linspace(0, 7, 240)
        x[192:] = 0
        result = run(x, "Naive", seq_len=24, pred_len=3)
        self.assertEqual(np.count_nonzero(result.truth), 0)
        self.assertTrue(np.isnan(result.scores.loc["Naive", "MAPE_pct"]))
