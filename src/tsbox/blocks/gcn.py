"""GCN · 两层图卷积和注意力汇聚后残差回投到输入通道。"""

import torch
from torch import nn

from tsbox.layers.graph import GraphEncoder


class GCN(nn.Module):
    """将门控图表示投影回原通道数，可直接放在其他网络前。"""

    def __init__(self, channels, adjacency=None, hidden=16, dropout=0.1, graph_gate_init=0.1):
        super().__init__()
        if adjacency is None:
            adjacency = torch.ones(channels, channels)
        self.encoder = GraphEncoder(channels, adjacency, hidden, dropout, graph_gate_init)
        self.project = nn.Linear(hidden, channels, bias=False)

    def forward(self, x):
        return x + self.project(self.encoder(x))
