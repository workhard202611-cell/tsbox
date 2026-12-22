"""Dummy 依据训练类先验选择类别，作为对照。"""


def features(x, sample_rate):
    return x.numpy().transpose(0, 2, 1).reshape(len(x), -1).copy()


def build(seed):
    from sklearn.dummy import DummyClassifier

    return DummyClassifier(strategy="prior")
