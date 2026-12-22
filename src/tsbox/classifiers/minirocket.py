"""MiniRocket 用 336 个卷积核提取判别特征，需要 .[rocket]。"""


def features(x, sample_rate):
    return x.numpy().transpose(0, 2, 1).copy()


def build(seed):
    from aeon.classification.convolution_based import MiniRocketClassifier

    return MiniRocketClassifier(n_kernels=336, random_state=seed, n_jobs=1)
