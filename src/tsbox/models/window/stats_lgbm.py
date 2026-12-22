"""Stats-LGBM · 将每通道的 19 个特征拼接为一行，每个预测步拟合 LightGBM。"""

from tsbox.models.regression.lightgbm import build as regressor
from tsbox.window import window_stats


def build(seed, **params):
    return regressor(seed, **params), features


def features(x, fit=False):
    return window_stats(x)
