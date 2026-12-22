"""检查构图、图预测、图形、光伏输入清理及图配置保存。"""

import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tsbox import (
    Results,
    build_feature_graph,
    demo_data,
    fit_model,
    make_block,
    make_model,
    prepare,
    run,
)


class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_edges_and_constant_channels(self):
        x = np.arange(20.0)
        features = np.stack([x, x**2, -x, np.ones_like(x)], axis=1)
        adj, corr = build_feature_graph(features)
        self.assertAlmostEqual(corr[0, 2], -1)
        self.assertAlmostEqual(adj[0, 1], np.corrcoef(x, x**2)[0, 1], places=5)
        self.assertFalse(adj[2:].any())
        adj, _ = build_feature_graph(features, positive_only=False, top_k=1, weighted=False)
        np.testing.assert_array_equal(adj, adj.T)
        self.assertEqual(adj[0, 2], 1)
        self.assertTrue((adj.diagonal() == 0).all())
        self.assertFalse(adj[3].any())
        empty, _ = build_feature_graph(features[:, [0, 2]], positive_only=True)
        self.assertFalse(empty.any())
        for method in ("correlation", "complete"):
            adj, corr = build_feature_graph(features[:, -1:], method=method)
            self.assertEqual(adj.shape, (1, 1))
            self.assertEqual(corr.shape, adj.shape)
            self.assertFalse(adj.any())

    def test_graph_uses_training_only(self):
        a = demo_data(200)
        b = a.copy()
        b.iloc[140:, 0] = b.iloc[140:, -1] * 300
        kw = dict(seq_len=12, pred_len=3, stride=3)
        da, db = prepare(a, **kw), prepare(b, **kw)
        params = dict(threshold=0.0, positive_only=False)
        for name in ("GCN-TCN", "GCN-LSTM", "GRU+GCN"):
            net, _ = fit_model(name, da, width=8, epochs=1, params=params)
            other, _ = fit_model(name, db, width=8, epochs=1, params=params)
            np.testing.assert_allclose(net.graph[1], a.iloc[:140].corr(), atol=1e-6)
            np.testing.assert_array_equal(net.graph[0], other.graph[0])
            torch.testing.assert_close(net(da.val.x), other(da.val.x))

    def test_gated_branches_and_normalization(self):
        x = torch.randn(3, 13, 4)
        for name in ("GCN-TCN", "GCN-LSTM"):
            for raw in (True, False):
                net = make_model(name, 13, 5, 4, width=8, train_x=x, graph={"use_raw_skip": raw})
                y = net(x)
                self.assertEqual(y.shape, (3, 5))
                y.square().mean().backward()
                self.assertTrue(torch.isfinite(net.core.encoder.gate.grad))
        for bad in (np.eye(3), np.full((4, 4), np.nan), -np.ones((4, 4))):
            with self.assertRaises(ValueError):
                make_block("GCN", 4, adjacency=bad)
        with self.assertRaises(ValueError):
            build_feature_graph(x, threshold=1.5)

    def test_solar_path_and_sentinels(self):
        df = demo_data(200).reset_index()
        df.columns = [
            "Time(year-month-day h:m:s)",
            "Relative humidity (%)",
            "Total irradiance",
            "Power (MW)",
        ]
        df.loc[3, "Relative humidity (%)"] = 6553.5
        df.loc[4, "Total irradiance"] = -0.8
        df.loc[5, "Power (MW)"] = -99
        with patch("pandas.read_excel", return_value=df) as read:
            data = prepare("solar", seq_len=12, pred_len=4, calendar=True)
        self.assertEqual(read.call_args.args[0].name, "solar.xlsx")
        self.assertTrue(np.isnan(data.frame["Relative humidity (%)"].iloc[3]))
        self.assertEqual(data.frame["Total irradiance"].iloc[4], 0)
        self.assertTrue(np.isnan(data.frame["Power (MW)"].iloc[5]))

    def test_calendar_and_graph_roundtrip(self):
        d = prepare("demo", seq_len=12, calendar=True, features=[])
        self.assertEqual(d.inputs[-1], "demand")
        self.assertEqual(d.train.x.shape[2], 5)
        self.assertAlmostEqual(d.frame.time_of_day_sin.iloc[6], 1.0)
        with self.assertRaisesRegex(ValueError, "时间"):
            prepare(np.arange(200), seq_len=12, calendar=True)
        r = run(
            "demo",
            ["Naive", "GCN-TCN"],
            seq_len=12,
            pred_len=4,
            stride=8,
            width=8,
            epochs=1,
            calendar=True,
        )
        self.assertFalse(r.failures)
        with tempfile.TemporaryDirectory() as folder:
            saved = Results.load(r.save(folder, plots="none"))
            self.assertEqual(saved.settings["graphs"], r.settings["graphs"])
            self.assertEqual(len(saved.settings["graphs"]["GCN-TCN"]["adjacency"]), 7)
