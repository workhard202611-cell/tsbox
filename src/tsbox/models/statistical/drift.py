"""Drift · 用窗口首尾观测估计每步增量，从末值沿直线外推。"""

import numpy as np

from ._base import Baseline


class Model(Baseline):
    def forecast(self, y):
        steps = np.arange(1, self.horizon + 1)
        last = y[:, -1:]
        return last + steps * (last - y[:, :1]) / (y.shape[1] - 1)
