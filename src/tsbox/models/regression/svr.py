"""SVR · 对每个预测步独立拟合径向基核支持向量回归。"""


def build(seed, **params):
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.svm import SVR

    defaults = dict(kernel="rbf", C=2.0, epsilon=0.05)
    return MultiOutputRegressor(SVR(**(defaults | params)))
