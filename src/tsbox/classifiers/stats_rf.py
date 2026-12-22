"""Stats-RF 对统计量和频域特征拟合随机森林。"""

from tsbox.window import window_stats


def features(x, sample_rate):
    return window_stats(x)


def build(seed):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
