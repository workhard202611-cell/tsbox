"""以原始单位评分。所有窗口、所有提前步等权。"""

import numpy as np
import pandas as pd
import torch
from torch import nn


def point_metrics(truth, prediction):
    y, p = np.asarray(truth, dtype=float), np.asarray(prediction, dtype=float)
    if y.shape != p.shape or not y.size or not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("实测与预测须同形、非空且为有限数值。")
    diff = p - y
    ae = np.abs(diff)
    mse, var = np.mean(diff**2), np.var(y)
    nz = y != 0
    den = np.abs(y) + np.abs(p)
    return {
        "MAE": ae.mean(),
        "RMSE": np.sqrt(mse),
        "MSE": mse,
        "R2": 1 - mse / var if var > 0 else np.nan,
        "MAPE_pct": 100 * np.mean(ae[nz] / np.abs(y[nz])) if nz.any() else np.nan,
        "sMAPE_pct": 200 * np.divide(ae, den, out=np.zeros_like(ae), where=den > 0).mean(),
        "MedAE": np.median(ae),
        "P90AE": np.quantile(ae, 0.9),
        "Bias": diff.mean(),
    }


def interval_metrics(truth, lower, upper, level=0.9, eta=10):
    """对应 interval_valuate1.m，AIS 采用其中的绝对平均分数定义。"""
    y, lo, hi = (np.asarray(a, dtype=float) for a in (truth, lower, upper))
    if not y.size or not all(np.isfinite(a).all() for a in (y, lo, hi)):
        raise ValueError("区间评分需要非空的有限数值。")
    if not 0 < level < 1 or not (y.shape == lo.shape == hi.shape) or np.any(lo > hi):
        raise ValueError("请检查上下界形状、顺序和置信水平。")
    coverage = ((lo <= y) & (y <= hi)).mean()
    width = (hi - lo).mean()
    normalized = width / np.ptp(y) if np.ptp(y) > 0 else np.nan
    penalty = 1 + np.exp(eta * (level - coverage)) if coverage < level else 1
    outside = np.maximum(0, np.maximum(lo - y, y - hi))
    return {
        "PICP": coverage,
        "MPIW": width,
        "PINAW": normalized,
        "CWC": normalized * penalty,
        "MPICD": np.abs((lo + hi) * 0.5 - y).mean(),
        "AIS": 2 * (1 - level) * width + 4 * outside.mean(),
    }


def score_table(truth, predictions):
    table = pd.DataFrame.from_dict(
        {name: point_metrics(truth, y) for name, y in predictions.items()}, orient="index"
    )
    return table.rename_axis("model").sort_values("MAE")


class QuantileLoss(nn.Module):
    """QRLayer.m 中的分位数损失，可作为独立训练目标。"""

    def __init__(self, q=0.5):
        super().__init__()
        if not 0 < q < 1:
            raise ValueError("分位数 q 需位于 (0, 1)。")
        self.q = q

    def forward(self, prediction, target):
        error = target - prediction
        return torch.maximum(self.q * error, (self.q - 1) * error).mean()
