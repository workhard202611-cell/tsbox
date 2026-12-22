"""统计模型共用的预测步数及连续目标校验。"""

import numpy as np


class Baseline:
    def __init__(self, horizon, length, series, period):
        self.horizon = horizon

    def predict(self, x):
        """仅使用最后一列目标历史，输出 [批量, 预测步]。"""
        values = np.asarray(x, dtype=float)[:, :, -1]
        return self.forecast(values)


def contiguous_series(series):
    if series is None:
        raise ValueError("请提供连续的训练目标 train_series。")
    series = np.asarray(series, dtype=float)
    if series.ndim != 1 or not series.size:
        raise ValueError("train_series 应为一维非空序列。")
    # 允许开头缺测，不拼接被长缺口隔开的片段。
    series = series[np.argmax(np.isfinite(series)) :]
    if not np.isfinite(series).all() or len(series) < 4:
        raise ValueError("此方法需要至少 4 个连续训练点，请检查训练目标的长缺口。")
    return series
