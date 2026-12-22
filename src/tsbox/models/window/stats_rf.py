"""Stats-RF · 对每通道 19 个统计与频域特征拟合多输出随机森林。"""

from tsbox.models.regression.randomforest import build as regressor
from tsbox.window import window_stats


def build(seed, **params):
    return regressor(seed, **params), features


def features(x, fit=False):
    return window_stats(x)
