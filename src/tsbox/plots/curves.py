"""预测曲线、逐步误差、预测区间和训练过程。"""

import numpy as np
from matplotlib.ticker import MaxNLocator

from .common import (
    CJK,
    INK,
    TEAL,
    colors,
    figure,
    label,
    legend,
    styled,
    time_label,
    time_values,
    vectors,
)


def _lines(ax, x, y, preds, target, *, rolling=False):
    ax.plot(
        x,
        y,
        ".-" if rolling else "o-",
        ms=2 if rolling else 4,
        color=INK,
        lw=1.8 if rolling else 2,
        label="Observed",
    )
    palette = colors(preds)
    for name, pred in preds.items():
        ax.plot(
            x,
            pred,
            marker=".",
            ms=2 if rolling else 6,
            ls="--" if name == "Naive" else "-",
            color=palette[name],
            label=label(name),
        )
    ax.set(ylabel=target, xlabel=time_label(x))
    ax.tick_params(axis="x", labelrotation=20)
    if not rolling:
        legend(ax, 4, fontsize=9)


def _window(ax, y, preds, times, window, origin, target):
    steps = y.shape[1]
    x = times[window] if times is not None else np.arange(1, steps + 1)
    _lines(ax, x, y[window], {k: v[window] for k, v in preds.items()}, target)
    if times is None:
        ax.set_xlabel("Forecast step")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if origin is not None:
        stamp = str(origin).replace("T", " ").split(".000000")[0]
        ax.set_title(f"Forecast origin {stamp}   /   {steps} step{'s' if steps > 1 else ''} ahead")


@styled
def plot_forecast(
    truth,
    predictions,
    *,
    times=None,
    lead=1,
    count=192,
    target="Value",
    title=None,
    window=0,
    origin=None,
):
    """多步预测沿用原 Notebook 的单次起报与固定步滚动对照。单列结果单独画折线。"""
    y, preds = vectors(truth, predictions)
    if not 1 <= lead <= y.shape[1] or count <= 0 or not 0 <= window < len(y):
        raise ValueError("window、lead 或 count 超出范围。")
    if times is not None:
        times = time_values(times).reshape(y.shape)
    j, part = lead - 1, slice(window, window + count)
    x = times[part, j] if times is not None else np.arange(len(y))[part]
    part_preds = {k: p[part, j] for k, p in preds.items()}
    if y.shape[1] == 1:
        fig = figure(8.6, 3.75)
        ax = fig.subplots()
        ax.grid(False)
        if times is None:
            x = x + 1
        ax.set_prop_cycle(
            color=["#0072bd", "#d95319", "#edb120", "#7e2f8e", "#77ac30", "#4dbeee", "#a2142f"]
        )
        ax.plot(x, y[part, j], "--*", lw=1.2, ms=5, label="真实值" if CJK else "Observed")
        for name, pred in part_preds.items():
            ax.plot(x, pred, lw=1.2, label=label(name))
        ax.set(xlabel=time_label(x) if times is not None else "timepoint", ylabel=target)
        ax.tick_params(labelsize=11)
        ax.spines[["left", "bottom"]].set_linewidth(1.2)
        legend(ax, frameon=False)
    else:
        fig = figure(12, 7)
        upper, ax = fig.subplots(2, 1)
        _window(upper, y, preds, times, window, origin, target)
        _lines(ax, x, y[part, j], part_preds, target, rolling=True)
        ax.set_title(f"Rolling forecasts   /   Step {lead}")
    if title is not None:
        ax.set_title(title)
    return fig


@styled
def plot_window(truth, predictions, *, window=0, origin=None, target="Value", times=None):
    y, preds = vectors(truth, predictions)
    if not 0 <= window < len(y):
        raise ValueError(f"window 需在 0 至 {len(y) - 1} 之间。")
    if times is not None:
        times = time_values(times).reshape(y.shape)
    fig = figure()
    _window(fig.subplots(), y, preds, times, window, origin, target)
    return fig


@styled
def plot_horizon(truth, predictions):
    y, preds = vectors(truth, predictions)
    fig = figure()
    ax = fig.subplots()
    steps = np.arange(1, y.shape[1] + 1)
    palette = colors(preds)
    for name, pred in preds.items():
        ax.plot(steps, np.abs(pred - y).mean(0), ".-", color=palette[name], label=label(name))
    ax.set(title="Mean absolute error by forecast horizon", xlabel="Forecast step", ylabel="MAE")
    if len(steps) <= 24:
        ax.set_xticks(steps)
    legend(ax)
    return fig


@styled
def plot_interval(
    truth,
    prediction,
    half_width,
    *,
    name="Forecast",
    level=0.9,
    lead=1,
    times=None,
    count=192,
    target="Value",
):
    y, preds = vectors(truth, {name: prediction})
    n, j = min(count, len(y)), lead - 1
    if not 0 <= j < y.shape[1] or count <= 0:
        raise ValueError("lead 或 count 超出范围。")
    x = time_values(times).reshape(y.shape)[:n, j] if times is not None else np.arange(n)
    w = np.broadcast_to(np.asarray(half_width), (y.shape[1],))[j]
    y, p = y[:n, j], preds[name][:n, j]
    fig = figure()
    ax = fig.subplots()
    ax.fill_between(x, p - w, p + w, color=TEAL, alpha=0.16, label=f"{level:.0%} prediction interval")
    ax.plot(x, y, ".-", ms=2, color=INK, lw=1.8, label="Observed")
    ax.plot(x, p, ".-", ms=2, color=colors([name])[name], label=label(name))
    ax.set(ylabel=target, xlabel=time_label(x))
    ax.tick_params(axis="x", labelrotation=20)
    legend(ax)
    return fig


@styled
def plot_future(future, *, target="Value"):
    names = [n for n in future if n not in ("lead", "time")]
    fig = figure()
    ax = fig.subplots()
    x = time_values(future["time"])
    palette = colors(names)
    for name in names:
        ax.plot(
            x,
            future[name],
            marker=".",
            ls="--" if name == "Naive" else "-",
            color=palette[name],
            label=label(name),
        )
    ax.set(ylabel=target, xlabel=time_label(x))
    ax.tick_params(axis="x", labelrotation=20)
    legend(ax)
    return fig


@styled
def plot_loss(training, loss="mse"):
    names = training.model.unique()
    if not len(names):
        raise ValueError("没有逐轮训练记录。")
    fig = figure(10, 2.5 * len(names))
    axes = fig.subplots(len(names), 1, squeeze=False).ravel()
    for ax, name in zip(axes, names):
        df = training[training.model == name]
        ax.plot(df.epoch, df.train_loss, ".-", color=TEAL, label="Training")
        ax.plot(df.epoch, df.val_loss, ".-", color="#c35419", label="Validation")
        best = df.loc[df.val_loss.idxmin()]
        ax.axvline(best.epoch, color="gray", ls="--", lw=1)
        ax.set(
            title=name,
            xlabel="Epoch",
            ylabel={"huber": "Huber", "quantile": "Quantile loss"}.get(loss, loss.upper()),
        )
        if len(df) <= 20:
            ax.set_xticks(df.epoch)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
    return fig
