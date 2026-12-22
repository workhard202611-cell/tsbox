"""Bagging · 对重采样后的窗口拟合多棵基回归树，再平均各树预测。"""


def build(seed, **params):
    from sklearn.ensemble import BaggingRegressor

    defaults = dict(random_state=seed, n_estimators=50)
    return BaggingRegressor(**(defaults | params))
