"""MultiRocketHydra 结合两种随机卷积特征分类，需要 .[rocket]。"""


def features(x, sample_rate):
    return x.numpy().transpose(0, 2, 1).copy()


def build(seed):
    from aeon.classification.convolution_based import MultiRocketHydraClassifier

    return MultiRocketHydraClassifier(n_kernels=4, n_groups=4, random_state=seed, n_jobs=1)
