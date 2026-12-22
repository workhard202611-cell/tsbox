"""只在训练段拟合外生特征变换。分解总在完成切窗后进行。"""

import numpy as np
import pandas as pd
import torch

from .catalog import canonical
from .decomposition import DECOMPOSITIONS, decompose

REDUCTIONS = ("PCA", "KPCA", "RF", "RFE")


def reduce_features(history, labels, train_end, method, count, seed=2026):
    """历史最后一列为目标。用训练段学得的变换处理所有段，保留目标历史。"""
    method = canonical(method, REDUCTIONS)
    features = history.iloc[:, :-1]
    if not 1 <= count <= features.shape[1]:
        raise ValueError(f"{method} 请设置 1 至 {features.shape[1]} 个外生特征，目标历史会额外保留。")
    if method in {"RF", "RFE"}:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.feature_selection import RFE

        # 只使用训练段内配对的 X[t] 和未插补的真实 y[t+1]。
        x = features.iloc[: train_end - 1].to_numpy(dtype=float)
        y = labels.iloc[1:train_end].to_numpy(dtype=float)
        valid = np.isfinite(x).all(1) & np.isfinite(y)
        forest = RandomForestRegressor(n_estimators=50, random_state=seed, min_samples_leaf=2)
        if method == "RF":
            importance = forest.fit(x[valid], y[valid]).feature_importances_
            keep = np.argsort(-importance)[:count]
        elif features.shape[1] == 1:
            keep = [0]
        else:
            selector = RFE(forest, n_features_to_select=count)
            keep = selector.fit(x[valid], y[valid]).get_support(indices=True)
        result = features.iloc[:, keep]
    else:
        from sklearn.decomposition import PCA, KernelPCA

        train = features.iloc[:train_end].dropna().to_numpy(dtype=float)
        if count > len(train):
            raise ValueError(f"{method} 训练段有效观测不足，请减少提取维数。")
        if method == "PCA":
            projector = PCA(n_components=count, svd_solver="full")
        else:
            # 核矩阵为二次空间开销。长序列按时序均匀选训练参照点。
            if len(train) > max(1024, count):
                train = train[np.linspace(0, len(train) - 1, max(1024, count), dtype=int)]
            projector = KernelPCA(n_components=count, kernel="rbf", random_state=seed)
        projector.fit(train)
        out = np.full((len(features), count), np.nan)
        ok = np.flatnonzero(features.notna().all(axis=1))
        for start in range(0, len(ok), 512):
            idx = ok[start : start + 512]
            out[idx] = projector.transform(features.iloc[idx].to_numpy(dtype=float))
        result = pd.DataFrame(
            out, index=features.index, columns=[f"{method}_{n + 1}" for n in range(count)]
        )
    return pd.concat([result, history.iloc[:, -1]], axis=1)


def add_components(x, method, modes=3, seed=2026):
    """x 为 CPU 历史窗 [B,T,C]。追加目标分量与残差，目标仍位于最后一列。"""
    method = canonical(method, DECOMPOSITIONS)
    parts = x.new_empty(len(x), x.size(1), modes + 1)
    for i, row in enumerate(x[..., -1]):
        if torch.isfinite(row).all():
            parts[i] = torch.from_numpy(decompose(row.numpy(), method, modes, seed=seed))
        else:
            parts[i].fill_(float("nan"))
    return torch.cat([x[..., :-1], parts, x[..., -1:]], dim=-1)
