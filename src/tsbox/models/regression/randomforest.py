"""RandomForest · 在样本与特征子集上训练多输出回归树，平均得到预测。"""


def build(seed, **params):
    from sklearn.ensemble import RandomForestRegressor

    defaults = dict(random_state=seed, n_estimators=50, max_features=0.7, min_samples_leaf=2)
    return RandomForestRegressor(**(defaults | params))
