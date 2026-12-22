"""MultiRocketHydra · 拼接 MultiRocket 和 Hydra 两种卷积特征，再缩放并做岭回归。"""

from ._rocket import RocketFeatures, ridge


def build(seed, n_kernels=336, n_groups=4, **params):
    if n_kernels < 84 or n_kernels % 84:
        raise ValueError("n_kernels 应为 84 的正整数倍。")
    from aeon.transformations.collection.convolution_based import HydraTransformer, MultiRocket

    opts = dict(random_state=seed, n_jobs=1)
    layers = [
        MultiRocket(n_kernels=n_kernels, **opts),
        HydraTransformer(n_kernels=4, n_groups=n_groups, output_type="numpy", **opts),
    ]
    return ridge(seed, **params), RocketFeatures(layers, min_length=10)
