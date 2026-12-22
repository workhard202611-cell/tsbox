"""LSH · 借助局部敏感哈希进行近似注意力，需要安装 .[reformer]。"""

from math import gcd

import torch
from torch import nn

from tsbox.layers.attention import ReformerLayer


class LSH(nn.Module):
    """Reformer 的局部敏感哈希自注意力，依赖 reformer-pytorch。"""

    def __init__(self, channels, heads=4, bucket_size=4):
        super().__init__()
        hidden = max(16, channels)
        self.input = nn.Linear(channels, hidden)
        self.net = ReformerLayer(None, hidden, gcd(hidden, heads), bucket_size=bucket_size)
        self.output = nn.Linear(hidden, channels)

    def forward(self, x):
        z = self.input(x)
        if self.training:
            out = self.net(z, z, z, None, None, None)[0]
        else:
            with torch.random.fork_rng(devices=[x.device] if x.is_cuda else []):
                torch.random.default_generator.manual_seed(2026)
                if x.is_cuda:
                    torch.cuda.manual_seed(2026)
                out = self.net(z, z, z, None, None, None)[0]
        return x + self.output(out)
