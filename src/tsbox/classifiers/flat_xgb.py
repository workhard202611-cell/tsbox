"""Flat-XGB 按通道展平原始序列，交给 XGBoost，需要 .[trees]。"""


def features(x, sample_rate):
    return x.numpy().transpose(0, 2, 1).reshape(len(x), -1).copy()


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
