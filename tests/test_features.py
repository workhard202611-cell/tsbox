"""检查训练段拟合降维、窗口分解和残差重建。"""

import unittest

import numpy as np
import torch

from tsbox import DECOMPOSITIONS, REDUCTIONS, decompose, demo_data, prepare, run, wavelet_denoise


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_reconstruct(self):
        rng = np.random.default_rng(42)
        for method in DECOMPOSITIONS:
            for x in [np.ones(32), np.linspace(0, 1, 31), rng.normal(size=65)]:
                with self.subTest(method=method):
                    parts = decompose(x, method)
                    self.assertEqual(parts.shape, (len(x), 4))
                    self.assertLess(abs(parts).max(), 25)
                    np.testing.assert_allclose(parts.sum(1), x, atol=1e-8)
                    np.testing.assert_allclose(parts, decompose(x, method))
        np.testing.assert_allclose(wavelet_denoise(np.ones(97)), 1, atol=1e-8)

    def test_fft_and_ssa(self):
        t = np.arange(64)
        x = np.sin(2 * np.pi * t / 8) + 0.3 * np.sin(2 * np.pi * t / 4)
        np.testing.assert_allclose(decompose(x, "FFT", 2)[:, -1], 0, atol=1e-9)
        np.testing.assert_allclose(decompose(x, "SSA", 4)[:, -1], 0, atol=1e-9)
        self.assertLess(np.abs(decompose(x, "VMD", 2)[:, -1]).mean(), 0.3)

    def test_grouped_and_filter_modes(self):
        t = np.arange(96)
        x = np.sin(2 * np.pi * t / 12)
        grouped = decompose(x, "SGMD", 2)
        self.assertLess(np.mean(grouped[:, -1] ** 2), 0.01)
        impulses = np.zeros(96)
        impulses[5::12] = 1
        filtered = decompose(impulses, "FMD", 2)
        self.assertGreater(np.max(np.abs(filtered[:, :2])), 0.1)
        self.assertLessEqual(np.max(np.abs(filtered[:, :2])), 1.5)
        np.testing.assert_allclose(filtered.sum(1), impulses, atol=1e-8)

    def test_training_only(self):
        for method in REDUCTIONS:
            with self.subTest(method=method):
                frame = demo_data(180)
                args = dict(
                    reduction=method,
                    components=1,
                    decomposition="SSA",
                    modes=2,
                    seq_len=24,
                    pred_len=4,
                    stride=4,
                )
                a = prepare(frame, **args)
                frame.iloc[144:, :] = 1e4
                b = prepare(frame, **args)
                self.assertEqual(len(a.inputs), 5)
                self.assertEqual(a.inputs[-1], "demand")
                torch.testing.assert_close(a.train.x, b.train.x)
                torch.testing.assert_close(a.val.x, b.val.x)
                torch.testing.assert_close(a.test.x[0], b.test.x[0])
                torch.testing.assert_close(a.latest[..., 1:4].sum(-1), a.latest[..., -1])

    def test_runnable(self):
        for method in DECOMPOSITIONS:
            with self.subTest(method=method):
                result = run(
                    demo_data(160),
                    ["Ridge", "GRU+SE"],
                    seq_len=24,
                    pred_len=3,
                    decomposition=method,
                    stride=16,
                    modes=2,
                    epochs=1,
                )
                self.assertFalse(result.failures)
                self.assertTrue(np.isfinite(result.scores.MAE).all())
