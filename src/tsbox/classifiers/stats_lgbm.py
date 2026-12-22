"""Stats-LGBM 对窗口统计特征训练 LightGBM，需要 .[trees]。"""

from tsbox.window import window_stats


def features(x, sample_rate):
    return window_stats(x)


def build(seed):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
        min_child_samples=2,
    )
