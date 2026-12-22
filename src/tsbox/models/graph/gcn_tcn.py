"""GCN-TCN · 用图卷积和节点注意力编码每个时刻，再接三级膨胀因果卷积。"""

import torch
from torch import nn

from tsbox.layers.graph import GraphEncoder


class _TemporalBlock(nn.Module):
    def __init__(self, cin, cout, kernel, dilation, dropout):
        super().__init__()
        layers = []
        for size in (cin, cout):
            layers.extend(
                (
                    nn.ConstantPad1d(((kernel - 1) * dilation, 0), 0),
                    nn.Conv1d(size, cout, kernel, dilation=dilation),
                    nn.BatchNorm1d(cout),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
            )
        self.net = nn.Sequential(*layers)
        self.skip = nn.Identity() if cin == cout else nn.Conv1d(cin, cout, 1)

    def forward(self, x):
        return torch.relu(self.net(x) + self.skip(x))


class Model(nn.Module):
    def __init__(
        self,
        adjacency,
        width,
        horizon,
        dropout,
        *,
        use_raw_skip=True,
        graph_gate_init=0.1,
        gcn_hidden=None,
    ):
        super().__init__()
        hidden = width // 2 if gcn_hidden is None else gcn_hidden
        if not isinstance(hidden, int) or hidden < 1:
            raise ValueError("gcn_hidden 需为正整数。")
        channels = len(adjacency)
        self.encoder = GraphEncoder(channels, adjacency, hidden, dropout, graph_gate_init)
        self.use_raw_skip = use_raw_skip
        size = hidden + (channels if use_raw_skip else 0)

        self.temporal = nn.Sequential(
            _TemporalBlock(size, width, 5, 1, dropout),
            _TemporalBlock(width, width, 5, 2, dropout),
            _TemporalBlock(width, width // 2, 5, 4, dropout),
        )
        size = width // 2
        self.head = nn.Sequential(
            nn.Linear(size, 2 * width),
            nn.ReLU(),
            nn.Identity(),
            nn.Linear(2 * width, horizon),
        )

    def forward(self, x):
        z = self.encoder(x)
        if self.use_raw_skip:
            z = torch.cat([x, z], dim=-1)
        z = self.temporal(z.transpose(1, 2))[:, :, -1]
        return self.head(z)
