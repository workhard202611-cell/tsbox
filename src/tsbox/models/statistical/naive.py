"""Naive · 在全部预测步重复最后一个观测值，作为持续性基线。"""

import numpy as np

from ._base import Baseline


class Model(Baseline):
    def forecast(self, y):
        return np.repeat(y[:, -1:], self.horizon, axis=1)
