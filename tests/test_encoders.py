"""检查共享编码器的输出、训练及窗口特征。"""

import unittest

import numpy as np
import torch

from tsbox import make_model, window_stats
from tsbox.catalog import ENCODERS
from tsbox.window import STAT_NAMES, vibration_features


class EncoderTests(unittest.TestCase):
    def test_channel_features(self):
        t = np.arange(64)
        x = np.stack([np.sin(2 * np.pi * t / 8), np.full_like(t, 2.0)], -1)[None]
        a = window_stats(x)
        self.assertEqual(a.shape, (1, 38))
        self.assertTrue(np.isfinite(a).all())
        self.assertEqual(a[0, STAT_NAMES.index("dominant_frequency")], 0.125)
        self.assertEqual(a[0, 19 + STAT_NAMES.index("mean")], 2)
        self.assertAlmostEqual(a[0, 15:19].sum(), 1)
        np.testing.assert_array_equal(a, window_stats(np.concatenate((x, x * 6)))[:1])
        b = vibration_features(x)
        self.assertEqual(b.shape, (1, 26))
        self.assertTrue(np.isfinite(b).all())
        self.assertEqual(b[0, 8], 6250)

    def test_odd_and_very_short_segments(self):
        torch.set_num_threads(1)
        for name in ENCODERS:
            for length in (2, 17):
                with self.subTest(name=name, length=length):
                    x = torch.randn(1, length, 3, requires_grad=True)
                    model = make_model(name + "+SE", length, 5, 3, width=8)
                    y = model(x)
                    self.assertEqual(y.shape, (1, 5))
                    y.sum().backward()
                    self.assertTrue(torch.isfinite(x.grad).all())
