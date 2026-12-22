"""LightGBM · 为每个提前步拟合一套 LightGBM 回归树，默认单线程。"""


def build(seed, **params):
    from lightgbm import LGBMRegressor
    from sklearn.multioutput import MultiOutputRegressor

    defaults = dict(random_state=seed, n_estimators=50, n_jobs=1, verbosity=-1, min_child_samples=5)
    return MultiOutputRegressor(LGBMRegressor(**(defaults | params)))
