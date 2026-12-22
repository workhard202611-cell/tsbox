"""训练数据、调参和解释分析。"""

from textwrap import fill

import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from scipy import stats

from .common import INK, TEAL, figure, label, short_label, styled

POSITIVE = "#a484c2"
NEGATIVE = "#6c9b7a"
CMAP = LinearSegmentedColormap.from_list("power", [NEGATIVE, "#f7f2ef", POSITIVE])


def feature_stats(train, target):
    """候选变量与目标的两种相关系数。VIF 回归中不包含目标。"""
    x = train.drop(columns=target).select_dtypes(include="number")
    x = x.loc[:, x.nunique() > 1]
    out = pd.DataFrame({m: x.corrwith(train[target], method=m) for m in ("pearson", "spearman")})
    values = x.dropna().to_numpy(dtype=float, copy=True)
    if len(values) <= len(x.columns):
        out["VIF"] = np.nan
        return out
    values -= values.mean(0)
    for i, key in enumerate(x.columns):
        others, y = np.delete(values, i, axis=1), values[:, i]
        errors = y - others @ np.linalg.lstsq(others, y, rcond=None)[0]
        total, residual = y @ y, errors @ errors
        out.loc[key, "VIF"] = total / residual if residual > total * 1e-12 else np.inf
    return out


@styled
def plot_series(train, target, count=672):
    series = train[target].iloc[:count]
    fig = figure(12, 3.4)
    ax, hist = fig.subplots(1, 2, width_ratios=(2.3, 1))
    ax.plot(series.index, series, lw=1.3, color=TEAL)
    ax.set(title=f"First {len(series)} training observations", ylabel=target)
    ax.tick_params(axis="x", labelrotation=25)
    hist.hist(train[target].dropna(), bins=35, color="#4164ac", rwidth=0.93)
    hist.set(title="Training distribution", xlabel=target, ylabel="Count")
    return fig


@styled
def plot_training_window(data, window=0):
    """沿用原 power_forecast.ipynb 的训练样本图。0 为最后一个可见的历史点。"""
    if not 0 <= window < len(data.train.starts):
        raise ValueError("window 超出训练窗口范围。")
    t = data.train.starts[window]
    past = data.restore(data.train.x[window, :, -1])
    future = data.frame.iloc[t : t + data.train.y.shape[1], -1]
    fig = figure()
    ax = fig.subplots()
    ax.plot(range(1 - len(past), 1), past, label="Observed history", color=TEAL)
    ax.plot(
        range(1, len(future) + 1), future, label="Forecast target", color="#cf5b23", marker=".", ms=5
    )
    ax.axvline(0, ls="--", lw=1, color="gray")
    ax.set(
        xlabel="Relative step (0 = latest observation)",
        ylabel=future.name,
        title=f"Training window  /  Forecast origin {data.frame.index[t - 1]}",
    )
    ax.legend()
    return fig


@styled
def plot_decomposition(signal, method="SSA", modes=3):
    from ..decomposition import decompose

    parts = decompose(signal, method, modes)
    fig = figure(10.2, 1.22 * (modes + 2) + 0.9)
    axes = fig.subplots(modes + 2, 1, sharex=True)
    axes[0].set_title(method)
    axes[0].plot(np.asarray(signal), lw=1.2)
    axes[0].set_ylabel("Original")
    for i, ax in enumerate(axes[1:]):
        ax.plot(parts[:, i], lw=1.2)
        ax.set_ylabel(f"IMF{i + 1}" if i < modes else "res")
    for ax in axes:
        ax.margins(x=0.01)
        ax.grid(False)
    axes[-1].set_xlabel("Time")
    return fig


@styled
def plot_search(table):
    fig = figure()
    ax = fig.subplots()
    ax.scatter(table.trial, table.val_mae, color="#848c97", s=26, alpha=0.65, label="Validation")
    ax.step(table.trial, table.best_mae, where="post", color=TEAL, lw=1.5, label="Best")
    ax.set(xlabel="Trial", ylabel="MAE")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    return fig


def _distribution(ax, frame, cmap):
    rng = np.random.default_rng(2026)
    n = len(frame.columns)
    colors = cmap.reversed()(
        np.r_[np.linspace(0.03, 0.30, (n + 1) // 2), np.linspace(0.70, 0.97, n // 2)]
    )
    for i, (_, series) in enumerate(frame.items()):
        x = series.dropna().to_numpy(dtype=float, copy=True)
        if not len(x):
            continue
        x -= np.median(x)
        x /= np.abs(x).mean() or 1
        x = np.sign(x) * np.log1p(np.abs(x))
        color = colors[i]
        if np.ptp(x) > 0:
            bodies = ax.violinplot(x, positions=[i], vert=False, widths=0.72, showextrema=False)[
                "bodies"
            ]
            bodies[0].set(facecolor=color, edgecolor=color, alpha=0.38, linewidth=2)
        ax.scatter(x, rng.normal(i, 0.055, len(x)), s=12, color=color, lw=0.25, alpha=0.55)
        ax.boxplot(
            x,
            positions=[i],
            vert=False,
            widths=0.22,
            whis=(5, 95),
            showfliers=False,
            boxprops=dict(color=color),
            whiskerprops=dict(color=color),
            capprops=dict(color=color),
            medianprops=dict(color=color, lw=2.8),
        )
    ax.axvline(0, color="#b8b8b8", ls="--", lw=1.5, zorder=0)
    ax.set_xlabel("Centered value (signed log)")


def _vif(ax, frame, target, cmap):
    if len(frame.columns) == 1:
        ax.set_axis_off()
        return
    values = feature_stats(frame, target).VIF.reindex(frame.columns).to_numpy()
    y = np.flatnonzero(np.isfinite(values))
    v = values[y]
    if len(v):
        colors = cmap((v - v.min()) / (np.ptp(v) or 1))
        ax.hlines(y, 0, v, color=colors, lw=2.6)
        ax.scatter(v, y, s=95, color=colors, edgecolor="white", lw=1, zorder=3)
        ax.set_xlim(0, max(1, v.max() * 1.12))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set(title="VIF value", xlabel="VIF")
    ax.grid(axis="x", color="#d9d9d9", ls="--", lw=0.7, alpha=0.75)


@styled
def plot_correlation(train, method="spearman", *, target=None, distribution=False):
    """原库下三角散点、对角线分布、上三角相关系数及显著性。默认末列为目标。"""
    if method not in {"spearman", "pearson", "kendall"}:
        raise ValueError("method 可选 spearman、pearson、kendall。")
    frame = train.select_dtypes(include="number")
    if frame.empty:
        raise ValueError("相关图需要数值列。")
    target = frame.columns[-1] if target is None else target
    names = [c for c in frame if c != target and frame[c].nunique() > 1] + [target]
    frame = frame[names]
    labels = [short_label(c) for c in names]
    if len(set(labels)) < len(names):
        labels = list(map(str, names))
    labels = [
        fill(s.replace("_", " "), width=8 if any("\u4e00" <= c <= "\u9fff" for c in s) else 13)
        for s in labels
    ]
    n = len(names)
    neg, pos = ("#D8861F", "#8577BB") if distribution else ("#B565A7", "#5AA469")
    cmap = LinearSegmentedColormap.from_list("corr", [neg, "#f7f2ef", pos])
    corr = {"spearman": stats.spearmanr, "pearson": stats.pearsonr, "kendall": stats.kendalltau}[method]
    # 原脚本使用紧贴的方格和单独的色条，避免自动布局在单元格之间留出空白。
    if distribution:
        fig = Figure(figsize=(max(13.5, 1.25 * n + 4), max(7.5, 0.82 * n + 0.8)), dpi=150)
        grid = fig.add_gridspec(
            1, 2, width_ratios=[0.82, 1.70], wspace=0.25, left=0.055, right=0.925, top=0.94, bottom=0.16
        )
        panel, matrix = grid[0], grid[1]
        bar = fig.add_axes([0.94, 0.16, 0.012, 0.78])
    else:
        fig = Figure(figsize=(max(9.6, 0.64 * n + 3.4), max(7.8, 0.62 * n + 2.1)), dpi=150)
        grid = fig.add_gridspec(
            2,
            2,
            width_ratios=[1, 0.24],
            height_ratios=[1, 0.035],
            left=0.135,
            right=0.965,
            top=0.84,
            bottom=0.12,
            wspace=0.035,
            hspace=0.14,
        )
        panel, matrix = grid[0, 1], grid[0, 0]
        bar = fig.add_subplot(grid[1, 0])
    gap = 0.08 if distribution else 0.005
    cells = matrix.subgridspec(n, n, wspace=gap, hspace=gap)
    for i, row in enumerate(names):
        for j, col in enumerate(names):
            ax = fig.add_subplot(cells[i, j], xticks=[], yticks=[])
            ax.grid(False)
            ax.spines[:].set(visible=True, color="#d0d0d0", linewidth=0.7)
            if i == j:
                x = frame[col].dropna().to_numpy(dtype=float)
                if len(x):
                    ax.hist(x, bins=24, density=True, color=pos, alpha=0.12, edgecolor="none")
                    if np.ptp(x) > 0:
                        xs = np.linspace(x.min(), x.max(), 120)
                        ax.plot(xs, stats.gaussian_kde(x)(xs), color=pos, lw=1.25)
            elif i > j:
                ax.scatter(frame[col], frame[row], color=neg, s=7, alpha=0.45, edgecolors="none")
            else:
                pair = frame[[col, row]].dropna()
                r, p = (
                    corr(pair[col], pair[row])
                    if len(pair) >= 3 and pair.nunique().min() > 1
                    else (np.nan, np.nan)
                )
                ax.set_facecolor(cmap((r + 1) / 2))
                value = f"{r:.3f}" if distribution else f"{r:.2f}"
                ax.text(
                    0.5,
                    0.61,
                    value if np.isfinite(r) else "NA",
                    fontsize=9.5,
                    ha="center",
                    va="center",
                    weight="bold",
                )
                stars = "*" * sum(p < threshold for threshold in (0.05, 0.01, 0.001))
                if stars:
                    ax.text(0.5, 0.35, stars, fontsize=8, ha="center", va="center", weight="bold")
            if i == 0 and not distribution:
                ax.set_xlabel(labels[j], rotation=90, labelpad=8, weight="bold")
                ax.xaxis.set_label_position("top")
            if i == n - 1 and distribution:
                ax.set_xlabel(labels[j], rotation=45, ha="right", labelpad=7, weight="bold")
            if j == 0:
                ax.set_ylabel(labels[i], rotation=0, ha="right", va="center", labelpad=8, weight="bold")
    ax = fig.add_subplot(panel, ylim=(n - 0.5, -0.5))
    ax.grid(False)
    ax.spines[:].set_visible(True)
    if distribution:
        _distribution(ax, frame, cmap)
    else:
        _vif(ax, frame, target, cmap)
    ax.set_yticks([])
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(-1, 1), cmap=cmap),
        cax=bar,
        orientation="vertical" if distribution else "horizontal",
        ticks=np.linspace(-1, 1, 11 if distribution else 9),
        format="%.1f" if distribution else "%.2f",
    )
    cb.set_label(f"{method.capitalize()} correlation", fontsize=13, weight="bold")
    return fig


def _unit(target):
    return "MW" if target == "Power (MW)" else target


def _heatmap(ax, values, names):
    limit = max(np.abs(values).max(), 1e-8)
    ax.grid(False)
    heat = ax.imshow(
        values.T, aspect="auto", interpolation="nearest", cmap=CMAP, vmin=-limit, vmax=limit
    )
    ax.set_yticks(np.arange(len(names)), names)
    ax.set_xlabel("Test samples (chronological order)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return heat


def _compact(table, target, top, lags=None):
    """保留外生变量，将未单列的滞后贡献按符号求和，使各项加上基线可还原预测。"""
    history = table.filter(regex="^lag:")
    if lags is None:
        lags = history.abs().mean().nlargest(top).index
    values = pd.concat([table.filter(regex="^feature:"), history[lags]], axis=1)
    other = history.drop(columns=lags)
    if not other.empty:
        values["Other lags (sum)"] = other.sum(axis=1)
    means = values.abs().mean().sort_values(ascending=False)
    channel = "Power" if target == "Power (MW)" else target
    labels = [
        short_label(c.removeprefix("feature:")).replace("lag:", f"{channel} lag ") for c in means.index
    ]
    return values[means.index], means, labels, other.columns


def _trend(ax, x, y, row, width):
    """原 shap_plot_NC.py 的局部平滑线，每一行单独缩放。"""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    if len(x) < 5 or np.ptp(x) < 1e-12:
        return
    lo, hi = np.percentile(x, [1, 99])
    keep = (x >= lo) & (x <= hi)
    x, inverse = np.unique(x[keep], return_inverse=True)
    if len(x) < 3:
        return
    y = np.bincount(inverse, weights=y[keep]) / np.bincount(inverse)
    frac = max(np.clip(120 / len(x), 0.18, 0.55), min(1, 4 / len(x)))
    y = lowess(y, x, frac=frac, it=2, is_sorted=True, return_sorted=False)
    if np.ptp(y) < 1e-12:
        return
    if len(y) >= 7:
        k = max(3, len(y) // 60)
        y = np.convolve(np.pad(y, k, mode="reflect"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    xs = np.interp(x, np.percentile(x, [2, 98]), [0, width])
    ys = np.interp(y, np.percentile(y, [5, 95]), [row + 0.325, row - 0.325])
    ax.plot(xs, ys, color="#625f5f", lw=0.9)


@styled
def plot_importance(table, name, data, top=8):
    """原库的平均绝对贡献、LOWESS 和贡献占比。data 采用本次预测的 prepare 结果。"""
    target = data.frame.columns[-1]
    values, means, labels, other = _compact(table, target, top)
    sample = data.test.x[table.window.to_numpy()].numpy()
    inputs = {f"feature:{c}": sample[:, -1, j] for j, c in enumerate(data.inputs[:-1])}
    inputs.update({f"lag:{k}": sample[:, -k, -1] for k in range(1, sample.shape[1] + 1)})
    if set(inputs) != set(table.filter(regex="^(feature|lag):")):
        raise ValueError("解释表与 data 的输入变量或历史长度不一致。")
    if len(other):
        inputs["Other lags (sum)"] = np.mean([inputs[k] for k in other], axis=0)
    n = len(labels)
    palette = CMAP(np.linspace(0.95, 0.05, n))
    fig = figure(6, max(5.5, 0.37 * n))
    ax = fig.subplots()
    ax.grid(False)
    ax.barh(range(n), means, color=palette, edgecolor="white", height=0.72)
    ax.set_yticks(range(n), labels)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, max(means.max() * 1.12, 1e-8))
    ax.set_xlabel(f"Mean |SHAP| ({_unit(target)})")
    ax.set_title(f"{label(name)}  (+{table.lead.iloc[0]}), N={len(table)}", loc="left")
    for i, col in enumerate(means.index):
        _trend(ax, inputs[col], values[col].to_numpy(), i, means.max() / 3)
    if means.sum() > 0:
        share = means.to_numpy() / means.sum()
        angles = (0.28 + np.cumsum(share) - share) * 2 * np.pi
        width = np.maximum(share * 2 * np.pi - 0.002, 0)
        radius = np.linspace(0.10, 0.34, n)
        rose = ax.inset_axes([0.43, 0.02, 0.55, 0.61], polar=True)
        rose.set_axis_off()
        rose.bar(angles, radius, width, align="edge", color=palette, ec="white", lw=0.8)
        rose.bar(
            angles,
            radius - 0.055,
            width,
            align="edge",
            color=["white", "whitesmoke"],
            ec="white",
            lw=0.6,
        )
        for i in range(min(6, n)):
            if share[i] >= 0.05:
                rose.text(
                    angles[i] + width[i] / 2,
                    radius[i] + 0.06,
                    f"{share[i]:.1%}",
                    ha="center",
                    va="center",
                )
    return fig


@styled
def plot_contributions(table, name, top=8, *, target="Value", lags=None):
    values, means, labels, _ = _compact(table, target, top, lags)
    fig = figure(11, max(5.3, 0.32 * len(labels) + 1.8))
    grid = fig.add_gridspec(2, 3, width_ratios=[16, 2.5, 0.5], height_ratios=[1, 4])
    top_ax = fig.add_subplot(grid[0, 0])
    top_ax.grid(False)
    top_ax.plot(np.arange(len(values)), table.prediction, color=POSITIVE, lw=1.5)
    top_ax.set(title=label(name), ylabel=target, xlim=(-0.5, len(values) - 0.5), xticks=[])
    top_ax.spines["bottom"].set_visible(False)
    ax = fig.add_subplot(grid[1, 0])
    heat = _heatmap(ax, values.to_numpy(), labels)
    ax.tick_params(axis="y", length=0)
    side = fig.add_subplot(grid[1, 1])
    side.grid(False)
    side.barh(range(len(means)), means, color=POSITIVE, height=0.72)
    side.set(ylim=ax.get_ylim(), yticks=[], xlabel="Mean\n|SHAP|")
    side.tick_params(axis="x", labelsize=9)
    side.spines["left"].set_visible(False)
    cb = fig.colorbar(heat, cax=fig.add_subplot(grid[1, 2]))
    cb.set_label(f"SHAP ({_unit(target)})")
    return fig


@styled
def plot_lags(table, name, *, target="Value", color=TEAL):
    lags = table.filter(regex="^lag:").abs().mean().to_numpy()
    fig = figure(11, 2.5)
    ax = fig.subplots()
    ax.bar(np.arange(1, len(lags) + 1), lags, color=color, width=0.84)
    ax.set(
        title=label(name),
        xlim=(0.3, len(lags) + 0.7),
        ylabel=f"Mean |SHAP| ({_unit(target)})",
        xlabel="Lag before the first forecast time (steps)",
    )
    ax.grid(axis="x", visible=False)
    step = max(1, int(np.ceil(len(lags) / 12)))
    ax.set_xticks(sorted({1, len(lags), *range(step, len(lags) + 1, step)}))
    return fig


@styled
def plot_sensitivity(table, name, *, target="Value"):
    """与原图一致，横向遮挡区间从最近的观测 0 起计。CSV 保持从 1 起计。"""
    impact = table.filter(regex="^mask:")
    labels = []
    for col in impact:
        first, last = (int(x) - 1 for x in col.removeprefix("mask:").split("-"))
        labels.append(f"{first}–{last}" if first != last else str(first))
    fig = figure(5.2, 7)
    bars, ax = fig.subplots(2, 1)
    bars.grid(False)
    bars.barh(range(len(labels)), impact.abs().mean(), color=POSITIVE)
    bars.set(title=label(name), xlabel=f"Mean |prediction change| ({_unit(target)})")
    bars.set_yticks(range(len(labels)), labels)
    bars.invert_yaxis()
    heat = _heatmap(ax, impact.to_numpy(), labels)
    fig.colorbar(heat, ax=ax, label=f"Prediction change ({_unit(target)})", fraction=0.045, pad=0.03)
    return fig


@styled
def plot_lime(table, name, top=12):
    """局部线性近似的分组系数。"""
    rows = table.head(top)
    fig = figure(8, max(3.8, 1.5 + 0.42 * len(rows)))
    ax = fig.subplots()
    ax.grid(False)
    ax.barh(
        np.arange(len(rows)),
        rows.effect,
        height=0.72,
        color=np.where(rows.effect >= 0, POSITIVE, NEGATIVE),
    )
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(np.arange(len(rows)), [short_label(s) for s in rows.group])
    ax.invert_yaxis()
    ax.set(title=f"{label(name)}   R² = {rows.local_r2.iloc[0]:.3f}", xlabel="LIME coefficient")
    return fig


@styled
def plot_pdp(table, name):
    """一维部分依赖图。阴影表示背景窗口间预测的分布。"""
    first = table.iloc[0]
    fig = figure()
    ax = fig.subplots()
    ax.fill_between(table.value, table.p10, table.p90, color="#0072bd", alpha=0.14, label="10–90%")
    ax.plot(table.value, table.prediction, color="#d95319", lw=2, label="Mean prediction")
    ax.set(
        title=label(name),
        xlabel=f"{short_label(first.feature)} (lag {first.lag})",
        ylabel="Partial dependence",
    )
    ax.legend()
    return fig
