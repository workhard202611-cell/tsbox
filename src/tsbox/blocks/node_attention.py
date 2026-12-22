"""NodeAttention · 在每个时间步独立学习各变量的重要性。"""

from torch import nn


class NodeAttention(nn.Module):
    """各时刻独立给变量打分。输入端用相对权重，图编码器内用加权池化。"""

    def __init__(self, channels, hidden=16, *, node_dim=1):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(node_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1, bias=False)
        )

    def forward(self, x):
        if x.ndim == 4:
            return (x * self.score(x).softmax(dim=2)).sum(2)
        weights = self.score(x.unsqueeze(-1)).squeeze(-1).softmax(dim=-1)
        return x * weights * x.size(-1)
