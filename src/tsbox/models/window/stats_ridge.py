"""Stats-Ridge · 对每通道 19 个窗口特征按训练集标准化，拟合岭回归。"""

from tsbox.models.regression.ridge import build as regressor
from tsbox.window import window_stats


def build(seed, **params):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), regressor(seed, **params)), features


def features(x, fit=False):
    return window_stats(x)
