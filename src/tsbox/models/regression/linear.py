"""Linear · 对展平的窗口拟合多输出普通最小二乘回归。"""


def build(seed, **params):
    from sklearn.linear_model import LinearRegression

    return LinearRegression(**params)
