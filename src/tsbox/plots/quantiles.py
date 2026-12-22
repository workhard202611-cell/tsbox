"""TimesFM 历史序列、分位数和区间。"""

import numpy as np
import pandas as pd

from .common import figure, styled


@styled
def plot_quantiles(history, quantiles, labels=None):
    """单序列或 [目标数,历史长度]，分位数最后一维依次为 P10 到 P90。"""
    x = np.atleast_2d(np.asarray(history, dtype=float))
    if isinstance(quantiles, pd.DataFrame):
        quantiles = quantiles[[f"p{i}" for i in range(10, 100, 10)]]
    q = np.asarray(quantiles, dtype=float)
    if q.ndim == 2:
        q = q[None]
    if x.ndim != 2 or q.ndim != 3 or q.shape[-1] != 9 or len(x) != len(q) or not x.size or not q.size:
        raise ValueError("历史和预测序列数应一致，分位数应为 [H,9] 或 [S,H,9]。")
    if labels is not None and len(labels) != len(x):
        raise ValueError("每个目标需要一个标签。")
    fig = figure(11, 3 * len(x))
    axes = fig.subplots(len(x), 1, sharex=True, squeeze=False)[:, 0]
    future = np.arange(q.shape[1]) + x.shape[1]
    for i, ax in enumerate(axes):
        ax.plot(x[i], color="black", lw=1.4, label="History")
        ax.axvline(x.shape[1] - 1, color="gray", linestyle="--", lw=1)
        ax.plot(
            future,
            q[i, :, 4],
            color="tab:blue",
            lw=2,
            label="Forecast",
            marker="o" if len(future) == 1 else None,
        )
        for low, high, alpha in ((0, 8, 0.15), (2, 6, 0.25)):
            label = f"P{10 * (low + 1)}–P{10 * (high + 1)}"
            if len(future) == 1:
                ax.vlines(
                    future, q[i, :, low], q[i, :, high], color="tab:blue", lw=7, alpha=alpha, label=label
                )
            else:
                ax.fill_between(
                    future, q[i, :, low], q[i, :, high], color="tab:blue", alpha=alpha, label=label
                )
        if labels is not None:
            ax.set_ylabel(str(labels[i]))
        ax.margins(x=0.01, y=0.19)
    axes[0].legend(ncol=4, loc="best")
    axes[-1].set_xlabel("Time step")
    return fig
