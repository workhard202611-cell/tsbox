"""GRNN · 按窗口间的欧氏距离计算高斯权重，加权汇总训练目标。"""

import numpy as np


class GRNN:
    """广义回归神经网络。按欧氏距离计算径向基权重，分批推理控制内存。"""

    def __init__(self, spread=None):
        self.spread = spread

    def fit(self, x, y):
        if self.spread is None:
            self.spread = np.sqrt(x.shape[1]) / 3
        if self.spread <= 0:
            raise ValueError("GRNN 的 spread 必须为正。")
        self.x, self.y = x, y
        return self

    def predict(self, x):
        from scipy.spatial.distance import cdist
        from scipy.special import softmax

        rows = []
        for start in range(0, len(x), 128):
            dist = cdist(x[start : start + 128], self.x, metric="sqeuclidean")
            weights = softmax(-np.log(2) * dist / self.spread**2, axis=1)
            rows.append(weights @ self.y)
        return np.concatenate(rows)


def build(seed, **params):
    return GRNN(**params)
