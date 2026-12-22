"""PatchAttention · 每个通道独立做时间片注意力。"""

from torch import nn
from torch.nn import functional as F

from .mha import MHA


class PatchAttention(nn.Module):
    """将每个通道的连续小片作为 token，独立做时间注意力。"""

    def __init__(self, channels, patch=8, hidden=16, heads=4, dropout=0.1):
        super().__init__()
        self.patch = patch
        self.embed = nn.Linear(patch, hidden)
        self.attn = MHA(hidden, heads, dropout)
        self.restore = nn.Linear(hidden, patch)

    def forward(self, x):
        b, t, c = x.shape
        padded = F.pad(x.transpose(1, 2), (0, -t % self.patch), mode="replicate")
        z = self.embed(padded.reshape(b * c, -1, self.patch))
        z = self.restore(self.attn(z)).reshape(b, c, -1)
        return x + z[:, :, :t].transpose(1, 2)
