"""沿用原 Notebook 的训练参照窗口、分组置换和时间遮挡方法。"""

import numpy as np
import pandas as pd
import torch

from .experiment import predict


def explain_history(model, data, *, samples=12, lead=1, paths=6, batch_size=64, seed=2026):
    """返回近似分组 Shapley 贡献及独立的遮挡实验。lag:1 是最近的目标观测。"""
    if min(samples, paths, batch_size) < 1 or not 1 <= lead <= data.test.y.size(1):
        raise ValueError("samples、paths 和 batch_size 必须为正，lead 需在预测区间内。")
    rng = np.random.default_rng(seed)
    idx = np.linspace(0, len(data.test.x) - 1, min(samples, len(data.test.x)), dtype=int)
    sample = data.test.x[idx]
    n, length, channels = sample.shape
    group = torch.arange(channels).expand(length, -1).clone()
    group[:, -1] += torch.arange(length - 1, -1, -1)
    labels = [f"feature:{c}" for c in data.inputs[:-1]]
    labels += [f"lag:{lag}" for lag in range(1, length + 1)]

    def values(x):
        return data.restore(predict(model, x, batch_size)[:, lead - 1])

    refs = data.train.x[rng.integers(len(data.train.x), size=paths)]
    base, actual = values(refs), values(sample)
    contributions = np.zeros((n, len(labels)))
    # 在一条置换路径上分批构造若干相邻状态，不一次物化全部路径。
    chunk = max(1, batch_size // n)
    for ref, start in zip(refs, base):
        order = rng.permutation(len(labels))
        rank = torch.as_tensor(order.argsort())[group]
        before = np.full(n, start)
        for i in range(0, len(order), chunk):
            section = order[i : i + chunk]
            mask = rank[None] <= torch.arange(i, i + len(section))[:, None, None]
            mixed = torch.where(mask[:, None], sample[None], ref)
            after = values(mixed.flatten(0, 1)).reshape(-1, n)
            contributions[:, section] += np.diff(np.vstack([before, after]), axis=0).T / paths
            before = after[-1]
    if not np.allclose(base.mean() + contributions.sum(1), actual, rtol=1e-4, atol=1e-4):
        raise ValueError("贡献之和与预测不一致，请检查模型评估时的随机性。")
    out = pd.DataFrame({"window": idx, "lead": lead, "baseline": base.mean(), "prediction": actual})
    out = pd.concat([out, pd.DataFrame(contributions, columns=labels)], axis=1)
    for block in np.array_split(np.arange(length), min(6, length))[::-1]:
        masked = sample.clone()
        masked[:, block, :] = 0  # 使用训练均值替代历史
        out[f"mask:{length - block[-1]}-{length - block[0]}"] = actual - values(masked)
    return out


def lime(model, data, *, window=0, lead=1, samples=256, segments=6, seed=2026):
    """对一个测试窗口做分组 LIME。用训练参照替换被遮挡组，并用邻域加权岭回归拟合模型输出。"""
    from sklearn.linear_model import Ridge

    if not 0 <= window < len(data.test.x) or not 1 <= lead <= data.test.y.size(1):
        raise ValueError("window 或 lead 超出范围。")
    x = data.test.x[window]
    length, channels = x.shape
    if not 1 <= segments <= length or samples < channels + segments + 1:
        raise ValueError("segments 需在 1 和窗口长度之间，samples 至少为输入通道数加分段数再加 1。")
    labels = data.inputs[:-1]
    groups = torch.arange(channels).expand(length, -1).clone()
    for block in np.array_split(np.arange(length), segments)[::-1]:
        groups[block, -1] = len(labels)
        labels.append(f"{data.inputs[-1]} [{length - block[-1]}-{length - block[0]}]")
    rng = np.random.default_rng(seed)
    keep = rng.random((samples, len(labels))) < 0.65
    keep[0], keep[1] = True, False
    reference = data.train.x.mean(0)
    mixed = torch.where(torch.from_numpy(keep)[:, groups], x, reference)
    output = data.restore(predict(model, mixed)[:, lead - 1])
    weights = np.exp(-(((1 - keep.mean(1)) / 0.5) ** 2))
    local = Ridge(alpha=1e-4).fit(keep, output, sample_weight=weights)
    table = pd.DataFrame(
        {
            "group": labels,
            "effect": local.coef_,
            "window": window,
            "lead": lead,
            "prediction": output[0],
            "local_prediction": local.predict(keep[:1])[0],
            "local_r2": local.score(keep, output, sample_weight=weights),
        }
    )
    return table.sort_values("effect", key=abs, ascending=False, ignore_index=True)


def partial_dependence(model, data, feature=None, *, lag=1, lead=1, points=21, samples=64):
    """在训练窗口中改变指定输入的单一滞后值，计算平均预测及窗口间的 10%、90% 分位数。"""
    feature = data.inputs[-1] if feature is None else feature
    if feature not in data.inputs:
        raise ValueError(f"可选输入列 {data.inputs}。")
    if not 1 <= lag <= data.train.x.size(1) or not 1 <= lead <= data.train.y.size(1):
        raise ValueError("lag 或 lead 超出范围。")
    if samples < 1 or points < 2:
        raise ValueError("samples 需为正，points 至少为 2。")
    x = data.train.x
    j = data.inputs.index(feature)
    grid = np.unique(np.quantile(x[:, -lag, j].numpy(), np.linspace(0.05, 0.95, points)))
    selected = x[np.linspace(0, len(x) - 1, min(samples, len(x)), dtype=int)]
    rows = []
    for value in grid:
        selected[:, -lag, j] = float(value)
        y = data.restore(predict(model, selected)[:, lead - 1])
        if feature in data.mean:
            value = value * data.std[feature] + data.mean[feature]
        rows.append((value, y.mean(), *np.quantile(y, [0.1, 0.9])))
    table = pd.DataFrame(rows, columns=["value", "prediction", "p10", "p90"])
    return table.assign(feature=feature, lag=lag, lead=lead)
