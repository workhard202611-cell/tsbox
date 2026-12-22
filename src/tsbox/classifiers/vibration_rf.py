"""Vibration-RF 用振动时频特征训练随机森林，sample_rate 应设为真实采样率。"""

from tsbox.window import vibration_features


def features(x, sample_rate):
    return vibration_features(x, sample_rate)


def build(seed):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
