"""XGBoost · 通过 XGBRegressor 在展平的窗口上训练提升树，默认单线程。"""


def build(seed, **params):
    from xgboost import XGBRegressor

    defaults = dict(random_state=seed, n_estimators=50, max_depth=4, n_jobs=1)
    return XGBRegressor(**(defaults | params))
