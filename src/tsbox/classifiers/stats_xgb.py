"""Stats-XGB 对窗口统计特征训练 XGBoost，需要 .[trees]。"""

from tsbox.window import window_stats


def features(x, sample_rate):
    return window_stats(x)


def build(seed):
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=seed,
        n_jobs=1,
    )
