"""SeasonalNaive · 循环使用最近一个完整周期，适合检查日周期等重复信号。"""

import numpy as np

from ._base import Baseline


class Model(Baseline):
    def __init__(self, horizon, length, series, period):
        super().__init__(horizon, length, series, period)
        self.period = min(length, 24) if period is None else period
        if not 1 <= self.period <= length:
            raise ValueError("周期 period 应在 1 和 seq_len 之间。")

    def forecast(self, y):
        steps = np.arange(1, self.horizon + 1)
        return y[:, -self.period + (steps - 1) % self.period]
