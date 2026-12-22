"""检查时间分段、窗口边界、缺口处理、尺度还原和未来信息隔离。"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tsbox.data import prepare


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame(
            {
                "y": np.arange(200.0),
                "x": np.arange(200.0) ** 2,
                "t": pd.date_range("2020", periods=200, freq="h"),
            }
        )

    def test_order_and_boundaries(self):
        data = prepare(self.df.iloc[::-1], target="y", time="t", seq_len=12, pred_len=4)
        self.assertEqual(list(data.frame), ["x", "y"])
        self.assertEqual(data.train.starts[[0, -1]].tolist(), [12, 136])
        self.assertEqual(data.val.starts[[0, -1]].tolist(), [140, 156])
        self.assertEqual(data.test.starts[[0, -1]].tolist(), [160, 196])
        np.testing.assert_allclose(data.restore(data.val.x[0, :, -1]), np.arange(128, 140), atol=1e-4)
        np.testing.assert_allclose(data.restore(data.val.y[0]), np.arange(140, 144), atol=1e-4)
        self.assertEqual(data.future_index[0], self.df.t.iloc[-1] + pd.Timedelta(hours=1))
        self.assertAlmostEqual(data.mean["y"], 69.5)

    def test_future_cannot_change_history(self):
        args = dict(target="y", time="t", seq_len=18, pred_len=3)
        ref = prepare(self.df, **args)
        self.df.loc[160:, ["x", "y"]] = 1e6
        changed = prepare(self.df, **args)
        torch.testing.assert_close(changed.train.x, ref.train.x)
        torch.testing.assert_close(changed.val.y, ref.val.y)
        torch.testing.assert_close(changed.test.x[0], ref.test.x[0])

    def test_missing_labels_never_filled(self):
        self.df.loc[170, "y"] = np.nan
        d = prepare(self.df, target="y", features=[], seq_len=10, pred_len=3)
        self.assertFalse(set([168, 169, 170]).intersection(d.test.starts))
        self.assertIn(171, d.test.starts)
        self.assertEqual(d.test.x.size(-1), 1)
        self.assertEqual(
            d.test.x[d.test.starts == 171, -1, -1].item(), d.test.x[d.test.starts == 171, -2, -1].item()
        )

    def test_invalid(self):
        for df in (self.df.drop(30), pd.concat([self.df, self.df.iloc[:1]])):
            with self.assertRaises(ValueError):
                prepare(df, time="t", target="y", seq_len=12, pred_len=3)
        with self.assertRaisesRegex(ValueError, "窗口"):
            prepare(self.df.iloc[:10], target="y", seq_len=10)
        with self.assertRaisesRegex(ValueError, "目标"):
            prepare(self.df, target="bad")
        with self.assertRaisesRegex(ValueError, "目标"):
            prepare(np.ones(300))

    def test_stride_and_series(self):
        data = prepare(np.arange(200.0), seq_len=8, pred_len=2, stride=3)
        self.assertEqual(data.test.starts.tolist(), list(range(160, 199, 3)))
        self.assertEqual(data.future_index.tolist(), [200, 201])
        self.assertEqual(data.latest.shape, (1, 8, 1))

    def test_split_exact_boundary_and_files(self):
        self.assertEqual(prepare().split, (504, 576))
        df = self.df.rename(columns={"y": "功率", "x": "风速 ", "t": "时间"})
        df.loc[160, "功率"] = -99
        with tempfile.TemporaryDirectory() as tmp:
            for ext in ("csv", "xlsx"):
                path = Path(tmp) / f"历史 数据.{ext}"
                if ext == "csv":
                    df.iloc[::-1].to_csv(path, index=False, encoding="utf-8-sig")
                else:
                    df.iloc[::-1].to_excel(path, index=False)
                data = prepare(
                    path,
                    time="时间",
                    target="功率",
                    features=["风速"],
                    missing=[-99],
                    seq_len=12,
                    pred_len=4,
                )
                self.assertEqual(data.inputs, ["风速", "功率"])
                self.assertEqual(data.test.starts[0], 161)
                self.assertEqual(data.observed(data.test)[0, 0], 161)
                self.assertEqual(data.future_index[0], self.df.t.iloc[-1] + pd.Timedelta(hours=1))
