"""SES · 在连续训练段估计单指数平滑系数，再按窗口更新水平值。"""

import numpy as np

from ._base import Baseline, contiguous_series


class Model(Baseline):
    def __init__(self, horizon, length, series, period):
        super().__init__(horizon, length, series, period)
        from statsmodels.tsa.holtwinters import SimpleExpSmoothing

        fit = SimpleExpSmoothing(contiguous_series(series), initialization_method="estimated").fit()
        self.alpha = fit.params["smoothing_level"]

    def forecast(self, y):
        level = y[:, :1]
        for value in y[:, 1:].T:
            level = self.alpha * value[:, None] + (1 - self.alpha) * level
        return np.repeat(level, self.horizon, axis=1)
