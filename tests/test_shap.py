"""使用已知滞后信号检查 SHAP 贡献、量纲、导出重载和极端绘图输入。"""

import importlib.util
import tempfile
import unittest
from io import BytesIO

import numpy as np
import pandas as pd
import torch
from torch import nn

from tsbox import Results, demo_data, explain_shap, prepare, run, summarize_shap
from tsbox.plots import (
    plot_adjacency,
    plot_feature_network,
    plot_quantiles,
    plot_relation_heatmap,
    plot_shap_beeswarm,
    plot_shap_dependence,
    plot_shap_features,
    plot_shap_heatmap,
    plot_shap_lags,
    plot_shap_local,
    render,
)


class ShapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    @unittest.skipUnless(importlib.util.find_spec("shap"), "需安装 shap")
    def test_linear_known_lag_and_units(self):
        data = prepare(demo_data(200), seq_len=9, pred_len=2)
        data.train.x = data.train.x[:1]
        model = nn.Sequential(nn.Flatten(), nn.Linear(27, 2, bias=False))
        with torch.no_grad():
            model[-1].weight.zero_()
            model[-1].weight[1, -3] = 2
        table = explain_shap(model, data, lead=2, samples=5, nsamples=8)
        self.assertTrue(model.training)
        self.assertEqual(len(table), 5 * 9 * 3)
        features, lags, absolute, signed = summarize_shap(table)
        self.assertEqual(features.iloc[0].feature, data.inputs[0])
        self.assertEqual(lags.iloc[-1].lag, 1)
        self.assertAlmostEqual(features.percent.sum(), 100)
        self.assertAlmostEqual(lags.iloc[-1].percent, 100)
        self.assertEqual(absolute.shape, (9, 3))
        self.assertEqual(signed.shape, absolute.shape)
        active = table[(table.lag == 1) & (table.feature == data.inputs[0])]
        expected = (active.input - data.mean.iloc[0]) / data.std.iloc[0] - data.train.x[0, -1, 0].item()
        np.testing.assert_allclose(active.shap, 2 * expected * data.std.iloc[-1], atol=1e-5)

    @unittest.skipUnless(importlib.util.find_spec("shap"), "需安装 shap")
    def test_roundtrip(self):
        r = run(
            demo_data(220),
            ["Naive", "GCN-TCN"],
            seq_len=9,
            pred_len=2,
            epochs=1,
            width=8,
            shap=3,
            shap_nsamples=8,
            lead=2,
        )
        self.assertFalse(r.failures)
        self.assertEqual(list(r.shap_values), ["GCN-TCN"])
        with tempfile.TemporaryDirectory() as tmp:
            rr = Results.load(r.save(tmp, plots="none"))
            pd.testing.assert_frame_equal(
                rr.shap_values["GCN-TCN"], r.shap_values["GCN-TCN"], check_dtype=False
            )
            plots = render(rr, tmp, plots="full", lead=2)
            self.assertTrue(any("shap" in f.name for f in plots))
            self.assertTrue(any("adjacency" in f.name for f in plots))

    def test_degenerate_plots(self):
        single = dict(adjacency=[[0]], relation=[[1]], features=["功率"])
        t = pd.DataFrame(dict(window=[0], lead=[1], lag=[1], feature=["功率"], input=[0.0], shap=[0.0]))
        figures = [
            plot_adjacency(single["adjacency"], single["features"]),
            plot_relation_heatmap(**single),
            plot_feature_network(**single),
            plot_quantiles(np.ones((2, 10)), np.ones((2, 3, 9)), labels=["A", "B"]),
            plot_shap_features(t),
            plot_shap_lags(t),
            plot_shap_heatmap(t, signed=True),
            plot_shap_beeswarm(t),
            plot_shap_dependence(t),
            plot_shap_local(t),
        ]
        for fig in figures:
            fig.savefig(BytesIO(), format="png", dpi=60)
            fig.clear()
