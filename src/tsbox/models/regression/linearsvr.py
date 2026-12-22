"""LinearSVR · 对每个预测步拟合线性支持向量回归，采用平方不敏感损失。"""


def build(seed, **params):
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.svm import LinearSVR

    defaults = dict(random_state=seed, dual="auto", loss="squared_epsilon_insensitive", max_iter=10000)
    return MultiOutputRegressor(LinearSVR(**(defaults | params)))
