"""非神经网络预测器。统一 fit_classical(...) 后 predict([B,T,C]) -> [B,H]。"""

from importlib import import_module

import numpy as np

from .catalog import CLASSICAL, FAMILIES, STATISTICAL, canonical, model_path


def _flatten(x, fit=False):
    return np.asarray(x).reshape(len(x), -1)


class WindowRegressor:
    """将二维回归器与其窗口特征函数放在一起，确保训练和预测的特征顺序一致。"""

    def __init__(self, name, x, y, seed, params):
        self.horizon = y.shape[1]
        self.name = name
        module = import_module(model_path(name))
        if name in FAMILIES["window"]:
            self.model, self.features = module.build(seed, **params)
        else:
            self.model, self.features = module.build(seed, **params), _flatten
        targets = np.asarray(y)
        if self.horizon == 1 and name in ("Bagging", "RandomForest", "XGBoost", "Stats-RF", "Stats-XGB"):
            targets = targets.ravel()
        self.model.fit(self.features(x, fit=True), targets)

    def predict(self, x):
        return np.asarray(self.model.predict(self.features(x))).reshape(len(x), self.horizon)


def fit_classical(name, x, y, *, train_series=None, period=None, seed=2026, **params):
    """x、y 分别为 [N,T,C] 和 [N,H]，train_series 与窗口使用相同的尺度。"""
    name = canonical(name, CLASSICAL)
    if x.ndim != 3 or y.ndim != 2 or len(x) != len(y) or x.shape[1] < 2 or not len(x):
        raise ValueError("训练数据需为 [N,T,C] 和 [N,H]，T 至少为 2。")
    if name in STATISTICAL:
        if params:
            raise ValueError(f"{name} 没有这些参数 {list(params)}。")
        return import_module(model_path(name)).Model(y.shape[1], x.shape[1], train_series, period)
    return WindowRegressor(name, x, y, seed, params)
