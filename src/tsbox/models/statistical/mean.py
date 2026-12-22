"""Mean · 所有预测步均取当前历史窗口目标列的算术平均值。"""

import numpy as np

from ._base import Baseline


class Model(Baseline):
    def forecast(self, y):
        return np.repeat(y.mean(1, keepdims=True), self.horizon, axis=1)
