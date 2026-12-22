"""检查插件形状与梯度、因果掩码和 RevIN 的还原行为。"""

import importlib.util
import unittest

import torch

from tsbox.blocks import BLOCKS, RevIN, make_block


class BlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_shapes_gradients_and_repeatability(self):
        for name in BLOCKS:
            if name == "LSH" and not importlib.util.find_spec("reformer_pytorch"):
                with self.subTest(name=name):
                    self.skipTest("需安装可选依赖 .[full]")
                continue
            for shape in [(1, 15, 1), (3, 32, 8), (2, 19, 3)]:
                with self.subTest(name=name, shape=shape):
                    x = torch.randn(shape, requires_grad=True)
                    block = make_block(name, shape[-1])
                    y = block(x)
                    self.assertEqual(y.shape, x.shape)
                    y.square().mean().backward()
                    self.assertTrue(torch.isfinite(x.grad).all())
                    block.eval()
                    torch.testing.assert_close(block(x), block(x))

    def test_causality(self):
        for name in ("CausalConv", "TCN", "CausalMHA", "Interpretable", "EMA", "Mamba"):
            with self.subTest(name=name):
                block = make_block(name, 3).eval()
                x = torch.randn(3, 18, 3)
                other = x.clone()
                other[:, 9:] += 50
                torch.testing.assert_close(block(x)[:, :9], block(other)[:, :9])

    def test_revin(self):
        x = torch.randn(2, 8, 4)
        z, stats = RevIN(4).normalize(x)
        torch.testing.assert_close(RevIN.restore(z, stats), x)
        torch.testing.assert_close(RevIN.restore(z[..., -1], stats), x[..., -1])

    def test_filters(self):
        x = torch.ones(3, 31, 4) * 3
        for name in ("NLM", "Haar", "FFT", "MovingAvg", "EMA"):
            with self.subTest(name=name):
                torch.testing.assert_close(make_block(name, 4)(x), x)
        y = torch.randn(3, 21, 4)
        torch.testing.assert_close(make_block("Haar", 4, threshold=0)(y), y)


if __name__ == "__main__":
    unittest.main()
