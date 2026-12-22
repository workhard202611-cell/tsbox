"""MiniRocket · 用固定卷积核产生随机特征，按训练集缩放后做岭回归。"""

from ._rocket import RocketFeatures, ridge


def build(seed, n_kernels=336, n_groups=4, **params):
    if n_kernels < 84 or n_kernels % 84:
        raise ValueError("n_kernels 应为 84 的正整数倍。")
    from aeon.transformations.collection.convolution_based import MiniRocket

    layers = [MiniRocket(n_kernels=n_kernels, random_state=seed, n_jobs=1)]
    return ridge(seed, **params), RocketFeatures(layers, min_length=9)
