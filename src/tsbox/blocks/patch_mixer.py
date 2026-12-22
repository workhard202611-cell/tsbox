"""PatchMixer · 在短片段中执行 TSMixer 的时间与通道混合。"""

from types import SimpleNamespace

from torch import nn
from torch.nn import functional as F


class PatchMixer(nn.Module):
    """在分片内运行 TSMixer 的时间、通道混合残差块。"""

    def __init__(self, channels, patch=8, hidden=32, dropout=0.1):
        super().__init__()
        from tsbox.models.linear.tsmixer import ResBlock

        self.patch = patch
        cfg = SimpleNamespace(seq_len=patch, enc_in=channels, d_model=hidden, dropout=dropout)
        self.net = ResBlock(cfg)

    def forward(self, x):
        b, t, c = x.shape
        z = F.pad(x.transpose(1, 2), (0, -t % self.patch), mode="replicate")
        patches = z.transpose(1, 2).reshape(-1, self.patch, c)
        return self.net(patches).reshape(b, -1, c)[:, :t]
