"""Holt · 在训练段估计二次指数平滑系数，按窗口更新水平和趋势后外推。"""

import numpy as np

from ._base import Baseline, contiguous_series


class Model(Baseline):
    def __init__(self, horizon, length, series, period):
        super().__init__(horizon, length, series, period)
        from statsmodels.tsa.holtwinters import Holt

        params = Holt(contiguous_series(series), initialization_method="estimated").fit().params
        self.alpha = params["smoothing_level"]
        self.beta = params["smoothing_trend"]

    def forecast(self, y):
        steps = np.arange(1, self.horizon + 1)
        level = y[:, :1]
        trend = y[:, 1:2] - level
        for value in y[:, 1:].T:
            previous = level
            level = self.alpha * value[:, None] + (1 - self.alpha) * (level + trend)
            trend = self.beta * (level - previous) + (1 - self.beta) * trend
        return level + steps * trend
