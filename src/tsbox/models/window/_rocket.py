"""在训练窗口拟合随机卷积核，供所有提前步共享。"""

import numpy as np


class RocketFeatures:
    def __init__(self, layers, min_length):
        self.layers = layers
        self.min_length = min_length

    def __call__(self, x, fit=False):
        import torch

        a = np.ascontiguousarray(np.asarray(x, dtype=np.float32).transpose(0, 2, 1))
        if a.shape[-1] < self.min_length:
            raise ValueError(f"该卷积核变换需要至少 {self.min_length} 个历史步。")
        threads = torch.get_num_threads()
        try:
            with torch.random.fork_rng(devices=[]):
                parts = [layer.fit_transform(a) if fit else layer.transform(a) for layer in self.layers]
        finally:
            if torch.get_num_threads() != threads:
                torch.set_num_threads(threads)
        return np.concatenate(parts, axis=1)


def ridge(seed, **params):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from tsbox.models.regression.ridge import build

    return make_pipeline(StandardScaler(), build(seed, **params))
