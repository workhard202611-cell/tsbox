"""变量作为节点。构图在模型初始化时完成，推理时不会用当前批次重估边。"""

from math import log

import numpy as np
import torch
from torch import nn


def build_feature_graph(
    train_x, method="correlation", threshold=0.35, top_k=3, weighted=True, positive_only=True
):
    """从训练行 [T,C] 或训练窗口 [N,T,C] 返回无自环邻接矩阵和有符号关系矩阵。"""
    if isinstance(train_x, torch.Tensor):
        train_x = train_x.detach().cpu().numpy()
    x = np.asarray(train_x, dtype=np.float64)
    if x.ndim not in (2, 3) or not x.size:
        raise ValueError("构图需要 [T,C] 或 [N,T,C] 的非空训练数据。")
    n = x.shape[-1]
    if method == "complete":
        full = np.ones((n, n), dtype=np.float32)
        return full - np.eye(n, dtype=np.float32), full
    if method != "correlation" or not 0 <= threshold <= 1:
        raise ValueError("method 取 correlation 或 complete，threshold 需在 [0,1]。")
    if top_k is not None and (not isinstance(top_k, int) or top_k < 0):
        raise ValueError("top_k 应为非负整数或 None。")

    x = x.reshape(-1, n)
    x = x[np.isfinite(x).all(axis=1)]
    if len(x) < 2:
        raise ValueError("估计相关图至少需要两个完整训练时刻。")
    x -= x.mean(axis=0)
    norms = np.linalg.norm(x, axis=0)
    x /= np.where(norms > 0, norms, 1)
    relation = (x.T @ x).clip(-1, 1).astype(np.float32)
    strength = relation.clip(min=0) if positive_only else np.abs(relation)
    np.fill_diagonal(strength, 0)
    strength[strength < threshold] = 0
    if top_k and top_k < n - 1:
        # 逐行选邻居，再取并集以保持无向图。阈值之外的边不自动补回。
        order = np.argsort(-strength, axis=1, kind="stable")
        np.put_along_axis(strength, order[:, top_k:], 0, axis=1)
        strength = np.maximum(strength, strength.T)
    adjacency = strength if weighted else (strength > 0).astype(np.float32)
    return adjacency, relation


def normalize_adjacency(adjacency, channels):
    """加自环后做 D^(-1/2) A D^(-1/2)，孤立节点仍能保留自身信息。"""
    a = torch.as_tensor(adjacency, dtype=torch.float32).detach()
    if a.shape != (channels, channels) or not torch.isfinite(a).all() or (a < 0).any():
        raise ValueError("邻接矩阵需为非负、有限的 [通道数,通道数] 方阵。")
    if not torch.allclose(a, a.T):
        raise ValueError("特征图需要对称邻接矩阵。")
    a = a.clone()
    a.fill_diagonal_(1)
    scale = a.sum(1).rsqrt()
    return scale[:, None] * a * scale[None, :]


class GraphEncoder(nn.Module):
    """两层静态图卷积、节点注意力和可训练的图分支门控。"""

    def __init__(self, channels, adjacency, hidden, dropout, graph_gate_init):
        super().__init__()
        if not 0 < graph_gate_init < 1:
            raise ValueError("graph_gate_init 应在 (0,1) 内。")
        self.register_buffer("adj_norm", normalize_adjacency(adjacency, channels))
        self.first = nn.Linear(1, hidden)
        self.second = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        from tsbox.blocks.node_attention import NodeAttention

        self.pool = NodeAttention(channels, hidden, node_dim=hidden)
        self.gate = nn.Parameter(torch.tensor(log(graph_gate_init / (1 - graph_gate_init))))

    def forward(self, x):
        z = torch.relu(self.adj_norm @ self.first(x.unsqueeze(-1)))
        z = torch.relu(self.adj_norm @ self.second(self.dropout(z)))
        return self.gate.sigmoid() * self.pool(z)
