"""GCN-LSTM · 用门控图表示和可选原始特征驱动两层 LSTM，读取末时间步。"""

import torch
from torch import nn

from tsbox.layers.graph import GraphEncoder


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
        self.temporal = nn.LSTM(size, width, num_layers=2, dropout=dropout, batch_first=True)
        size = width
        self.head = nn.Sequential(
            nn.Linear(size, 2 * width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, horizon),
        )

    def forward(self, x):
        z = self.encoder(x)
        if self.use_raw_skip:
            z = torch.cat([x, z], dim=-1)
        z = self.temporal(z)[0][:, -1]
        return self.head(z)
