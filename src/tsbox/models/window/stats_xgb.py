"""Stats-XGB · 将每通道的 19 个特征拼接为一行，用 XGBoost 回归。"""

from tsbox.models.regression.xgboost import build as regressor
from tsbox.window import window_stats


def build(seed, **params):
    return regressor(seed, **params), features


def features(x, fit=False):
    return window_stats(x)
