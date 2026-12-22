"""Ridge · 用 L2 正则约束多输出线性回归系数，缓解特征共线性。"""


def build(seed, **params):
    from sklearn.linear_model import Ridge

    defaults = dict(alpha=1.0)
    return Ridge(**(defaults | params))
