"""FFT · 保留直流项和幅度最大的频率。"""

import torch
from torch import nn


class FFTFilter(nn.Module):
    """各样本、各变量独立选取谱峰，保留直流分量。"""

    def __init__(self, channels, top_k=4):
        super().__init__()
        self.top_k = top_k

    def forward(self, x):
        spectrum = torch.fft.rfft(x, dim=1)
        peaks = spectrum[:, 1:].abs().topk(min(self.top_k, spectrum.size(1) - 1), dim=1).indices + 1
        mask = torch.zeros_like(spectrum.real).scatter_(1, peaks, 1)
        mask[:, 0] = 1
        return torch.fft.irfft(spectrum * mask, n=x.size(1), dim=1)
