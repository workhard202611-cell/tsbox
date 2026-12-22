"""检查神经预测、单变量短序列、反向传播、配置约束和频域注意力。"""

import importlib.util
import unittest

import torch

from tsbox.catalog import BLENDS, CLASSICAL, MODELS
from tsbox.neural import make_model


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_neural_models(self):
        for name in MODELS:
            if name in CLASSICAL or name in BLENDS:
                continue
            if name == "Reformer" and importlib.util.find_spec("reformer_pytorch") is None:
                with self.subTest(name=name):
                    self.skipTest("需安装可选依赖 .[full]")
                continue
            with self.subTest(name=name):
                torch.manual_seed(41)
                x = torch.randn(3, 96, 3)
                model = make_model(name + "+SE", 96, 8, 3, train_x=x)
                y = model(x)
                self.assertEqual(y.shape, (3, 8))
                self.assertTrue(y.isfinite().all())
                y.square().mean().backward()
                self.assertTrue(
                    all(
                        p.grad is not None and p.grad.isfinite().all() for p in model.blocks.parameters()
                    )
                )
                self.assertTrue(
                    all(p.grad is None or p.grad.isfinite().all() for p in model.core.parameters())
                )
                model.eval()
                with torch.no_grad():
                    single = model(x[:1])
                    self.assertTrue(single.isfinite().all())
                    torch.testing.assert_close(single, model(x)[:1], rtol=1e-3, atol=1e-4)

    def test_short_single_variable(self):
        for name in MODELS:
            if (
                name in CLASSICAL
                or name in BLENDS
                or (name == "Reformer" and not importlib.util.find_spec("reformer_pytorch"))
            ):
                continue
            with self.subTest(name=name):
                x = torch.randn(2, 31, 1)
                model = make_model(name, 31, 1, 1, train_x=x)
                y = model(x)
                self.assertEqual(y.shape, (2, 1))
                y.square().mean().backward()
                self.assertTrue(y.isfinite().all())
                with torch.no_grad():
                    self.assertTrue(model.eval()(x[:1]).isfinite().all())

    def test_short_koopa_is_stable(self):
        for seed in (0, 1, 4, 9):
            torch.manual_seed(seed)
            x = torch.randn(4, 8, 1)
            net = make_model("Koopa+SE", 8, 1, train_x=x).eval()
            with torch.no_grad():
                one = net(x[:1])
                torch.testing.assert_close(one, net(x[:1]), atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(one, net(x)[:1], atol=3e-4, rtol=0.002)

    def test_lightts_small_width_keeps_both_branches(self):
        for width in (8, 12):
            model = make_model("LightTS", seq_len=16, pred_len=2, channels=3, width=width)
            self.assertTrue(all(p.numel() for p in model.parameters()))
            model(torch.randn(2, 16, 3)).square().mean().backward()
            for layer in (model.core.layer_1, model.core.layer_2):
                self.assertGreater(layer.spatial_proj[0].weight.grad.abs().sum().item(), 0)

    def test_bad_inputs(self):
        with self.assertRaisesRegex(ValueError, "RevIN"):
            make_model("GRU+SE+RevIN")
        with self.assertRaisesRegex(ValueError, "未知"):
            make_model("GRU+unknown")
        with self.assertRaisesRegex(ValueError, "Koopa"):
            make_model("Koopa")
        with self.assertRaisesRegex(ValueError, "期望"):
            make_model("DLinear")(torch.zeros(1, 12))

    def test_fourier_cross_attention_uses_value_projection(self):
        from tsbox.layers.fourier import FourierCrossAttention

        layer = FourierCrossAttention(8, 8, 16, 24, modes=6, num_heads=2)
        q = torch.randn(2, 16, 2, 4)
        k = torch.randn(2, 24, 2, 4)
        v = torch.randn_like(k, requires_grad=True)
        out, _ = layer(q, k, v, None)
        out.square().sum().backward()
        self.assertIsNotNone(v.grad)
        self.assertGreater(v.grad.abs().sum(), 0)
        zero, _ = layer(q, k, torch.zeros_like(v), None)
        torch.testing.assert_close(zero, torch.zeros_like(zero))


if __name__ == "__main__":
    unittest.main()
