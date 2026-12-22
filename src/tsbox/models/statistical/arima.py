"""ARIMA · 在训练段拟合无趋势的 ARIMA(1,1,0)，根据末两点增量递推多步。"""

import numpy as np

from ._base import Baseline, contiguous_series


class Model(Baseline):
    def __init__(self, horizon, length, series, period):
        super().__init__(horizon, length, series, period)
        from statsmodels.tsa.arima.model import ARIMA

        fit = ARIMA(contiguous_series(series), order=(1, 1, 0), trend="n").fit()
        if not fit.mle_retvals.get("converged", True):
            raise ValueError("ARIMA 未收敛，请检查训练数据。")
        self.weights = np.cumsum(fit.arparams[0] ** np.arange(1, horizon + 1))

    def forecast(self, y):
        last = y[:, -1:]
        return last + (last - y[:, -2:-1]) * self.weights
