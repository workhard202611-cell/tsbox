"""单一预测步的 Gradient SHAP，保留样本、滞后步、输入特征三维信息。"""

import numpy as np
import pandas as pd
import torch
from torch import nn


class _Lead(nn.Module):
    def __init__(self, model, lead):
        super().__init__()
        self.model, self.lead = model, lead

    def forward(self, x):
        return self.model(x)[:, self.lead - 1 : self.lead]


def explain_shap(model, data, *, lead=1, samples=12, background=32, nsamples=100, seed=2026):
    """背景取自训练集，解释测试窗口，lag=1 对应最近观测。贡献值为目标原单位。"""
    if not isinstance(model, nn.Module):
        raise ValueError("Gradient SHAP 需要独立的 PyTorch 预测器。")
    if not 1 <= lead <= data.test.y.size(1) or min(samples, background, nsamples) < 1:
        raise ValueError("预测步数越界或 SHAP 样本数非正。")
    import shap

    device = next(model.parameters()).device
    rng = np.random.default_rng(seed)
    train = data.train.x
    bg = train[rng.choice(len(train), min(background, len(train)), replace=False)].to(device)
    ids = np.linspace(0, len(data.test.x) - 1, min(samples, len(data.test.x)), dtype=int)
    x = data.test.x[ids].to(device)
    state = np.random.get_state()
    training = model.training
    try:
        # cuDNN 的 RNN 评估模式无法反传输入梯度。
        with torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
            explainer = shap.GradientExplainer(
                _Lead(model, lead).eval(), bg, batch_size=min(nsamples, 32)
            )
            values = explainer.shap_values(x, nsamples=nsamples, rseed=seed)
    finally:
        np.random.set_state(state)
        model.train(training)
    if isinstance(values, list):
        values = values[0]
    values = np.asarray(values)
    if values.shape == (*x.shape, 1):
        values = values[..., 0]
    if values.shape != tuple(x.shape) or not np.isfinite(values).all():
        raise ValueError(f"SHAP 返回异常，预期 {tuple(x.shape)}，实际 {values.shape}。")

    # 还原原始变量。降维分量和分解分量保留进入模型时的数值。
    raw = x.detach().cpu().numpy().astype(np.float64)
    for j, col in enumerate(data.inputs):
        if col in data.mean:
            raw[:, :, j] = raw[:, :, j] * data.std[col] + data.mean[col]
    n, length, channels = raw.shape
    return pd.DataFrame(
        {
            "window": np.repeat(ids, length * channels),
            "lead": lead,
            "lag": np.tile(np.repeat(np.arange(length, 0, -1), channels), n),
            "feature": np.tile(list(map(str, data.inputs)), n * length),
            "input": raw.ravel(),
            "shap": values.ravel() * data.std.iloc[-1],
        }
    )


def summarize_shap(table):
    """返回特征贡献表、滞后贡献表、平均绝对贡献矩阵和平均有符号贡献矩阵。"""
    if table.empty or table.lead.nunique() != 1:
        raise ValueError("每次汇总应提供同一预测步的非空 SHAP 表。")
    group = table.groupby(["lag", "feature"], sort=False)["shap"]
    signed = group.mean().unstack().sort_index(ascending=False)
    absolute = table["shap"].abs().groupby([table.lag, table.feature], sort=False).mean().unstack()
    absolute = absolute.reindex_like(signed)

    def summary(total):
        share = total / total.sum() * 100 if total.sum() > 0 else total * 0
        return pd.DataFrame({"mean_abs_shap": total, "percent": share}).reset_index()

    features = summary(absolute.sum(axis=0).sort_values(ascending=False))
    lags = summary(absolute.sum(axis=1))
    return features, lags, absolute, signed
