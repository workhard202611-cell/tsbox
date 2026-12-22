"""RFFSVR · 各预测步共享随机傅里叶特征以近似核映射，再分别拟合线性 SVR。"""


def build(seed, **params):
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.svm import LinearSVR

    seeded = dict(random_state=seed)
    # fitrkernel 的近似核思路。所有提前步共用同一组随机傅里叶特征。
    from sklearn.kernel_approximation import RBFSampler
    from sklearn.pipeline import make_pipeline

    options = dict(params)
    features = RBFSampler(
        gamma=options.pop("gamma", "scale"), n_components=options.pop("n_components", 256), **seeded
    )
    defaults = dict(
        **seeded, dual="auto", loss="squared_epsilon_insensitive", epsilon=0.05, max_iter=10000
    )
    return make_pipeline(features, MultiOutputRegressor(LinearSVR(**(defaults | options))))
