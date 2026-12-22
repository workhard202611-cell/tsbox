"""GBDT · 分别为每个预测步训练逐轮拟合残差的梯度提升树。"""


def build(seed, **params):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.multioutput import MultiOutputRegressor

    defaults = dict(random_state=seed, n_estimators=50)
    return MultiOutputRegressor(GradientBoostingRegressor(**(defaults | params)))
