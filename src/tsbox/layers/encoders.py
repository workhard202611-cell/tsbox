"""从时序分类实验整理的一维特征提取器。外部窗口统一为 [B,T,C]。"""

import torch
from torch import nn
from torch.nn import functional as F


def conv1d(cin, cout, kernel=3, *, group=False, relu=True):
    norm = nn.GroupNorm(1, cout) if group else nn.BatchNorm1d(cout)
    layers = [nn.Conv1d(cin, cout, kernel, padding=kernel // 2, bias=False), norm]
    if relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class ResidualUnit(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            conv1d(cin, cout, 7), conv1d(cout, cout, 5), conv1d(cout, cout, relu=False)
        )
        self.skip = conv1d(cin, cout, 1, relu=False) if cin != cout else nn.Identity()

    def forward(self, x):
        return F.relu(self.net(x) + self.skip(x))


class UNet(nn.Module):
    def __init__(self, channels, w):
        super().__init__()

        def double(a, b):
            return nn.Sequential(conv1d(a, b, group=True), conv1d(b, b, group=True))

        self.down = nn.ModuleList([double(channels, w), double(w, 2 * w), double(2 * w, 4 * w)])
        self.bottom = double(4 * w, 8 * w)
        self.up = nn.ModuleList([double(12 * w, 4 * w), double(6 * w, 2 * w), double(3 * w, w)])

    def forward(self, x):
        skips = []
        for layer in self.down:
            skips.append(layer(x))
            x = F.max_pool1d(skips[-1], 2, ceil_mode=True)
        x = self.bottom(x)
        for layer, skip in zip(self.up, reversed(skips)):
            x = F.interpolate(x, size=skip.size(-1), mode="linear", align_corners=False)
            x = layer(torch.cat([x, skip], 1))
        return x


class InceptionUnit(nn.Module):
    def __init__(self, channels, w):
        super().__init__()
        b = w if channels > 1 else 1
        self.reduce = nn.Conv1d(channels, b, 1, bias=False) if channels > 1 else nn.Identity()
        self.convs = nn.ModuleList(nn.Conv1d(b, w, k, bias=False) for k in (40, 20, 10))
        self.pool = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(channels, w, 1, bias=False))
        self.norm = nn.BatchNorm1d(4 * w)

    def forward(self, x):
        z = self.reduce(x)
        # 偶数卷积核的 same 填充右侧多补一个时间步。
        branches = [
            conv(F.pad(z, (conv.kernel_size[0] // 2 - 1, conv.kernel_size[0] // 2)))
            for conv in self.convs
        ]
        return F.relu(self.norm(torch.cat([*branches, self.pool(x)], 1)))


class InceptionStack(nn.Module):
    def __init__(self, channels, w):
        super().__init__()
        self.branch = nn.Sequential(
            InceptionUnit(channels, w), InceptionUnit(4 * w, w), InceptionUnit(4 * w, w)
        )
        self.skip = conv1d(channels, 4 * w, 1, relu=False)

    def forward(self, x):
        return F.relu(self.branch(x) + self.skip(x))


class FeatureBlock(nn.Module):
    """保留各时间步，将新特征投影回输入通道后作残差相加。"""

    def __init__(self, unit, channels, width=16):
        super().__init__()
        features = 4 * width if unit is InceptionUnit else width
        self.net = nn.Sequential(unit(channels, width), nn.Conv1d(features, channels, 1))

    def forward(self, x):
        return x + self.net(x.transpose(1, 2)).transpose(1, 2)
