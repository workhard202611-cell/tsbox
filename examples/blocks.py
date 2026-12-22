"""对比输入插件与手工组合，并检查反向传播能否到达输入。"""

import torch
from torch import nn

from tsbox import block_path, make_block, make_model, model_path


def main():
    torch.manual_seed(2026)
    x = torch.randn(4, 48, 8, requires_grad=True)
    spec = "GRU+RevIN+SE"
    print(model_path(spec), block_path("SE"))
    network = make_model(spec, seq_len=48, pred_len=6, channels=8)
    y = network(x)
    assert y.shape == (4, 6)
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    stem = nn.Sequential(make_block("SE", 8, reduction=4), make_block("MHA", 8, heads=2))
    features = stem(x.detach())
    assert features.shape == x.shape
    print("预测形状", tuple(y.shape), "特征形状", tuple(features.shape))


if __name__ == "__main__":
    main()
