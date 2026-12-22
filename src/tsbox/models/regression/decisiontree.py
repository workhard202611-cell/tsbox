"""DecisionTree · 拟合一棵多输出回归树，用叶节点最小样本数控制复杂度。"""


def build(seed, **params):
    from sklearn.tree import DecisionTreeRegressor

    defaults = dict(random_state=seed, min_samples_leaf=3)
    return DecisionTreeRegressor(**(defaults | params))
