"""GCN 多步解释图。在原输入单位中着色，在目标单位中显示贡献。"""

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator

from ..shapley import summarize_shap
from .common import figure, short_label, styled

POS, NEG, ZERO = "#a484c2", "#6c9b7a", "#9aa7a7"
SIGNED = LinearSegmentedColormap.from_list("signed_shap", [NEG, "#f7f2ef", POS])
ABSOLUTE = LinearSegmentedColormap.from_list("abs_shap", ["#fbfafb", "#e6ddec", POS])


def _ticks(n):
    return np.unique(np.linspace(0, n - 1, min(16, n), dtype=int))


@styled
def plot_shap_features(table, top=16):
    features = summarize_shap(table)[0].head(top).iloc[::-1]
    fig = figure(8, max(2.8, 0.34 * len(features) + 1))
    ax = fig.subplots()
    values = features.mean_abs_shap.to_numpy()
    limit = values.max() or 1
    ax.barh(range(len(features)), values, color=POS, alpha=0.72, edgecolor="white", lw=0.9)
    ax.set_yticks(range(len(features)), [short_label(c) for c in features.feature])
    for i, (v, pct) in enumerate(zip(values, features.percent)):
        ax.text(v + limit * 0.012, i, f"{pct:.1f}%", va="center", fontsize=9, color="#333333")
    ax.set(xlim=(0, limit * 1.16), xlabel="Mean |SHAP| summed over lags")
    ax.grid(False, axis="y")
    return fig


@styled
def plot_shap_lags(table):
    lags = summarize_shap(table)[1]
    x = np.arange(len(lags))
    fig = figure(9, 3.5)
    ax = fig.subplots()
    ax.bar(x, lags.mean_abs_shap, color=NEG, alpha=0.72, edgecolor="white", lw=0.8)
    ax.plot(x, lags.mean_abs_shap, color="#625F5F", lw=1.1, marker="o", ms=3.5)
    ticks = _ticks(len(x))
    ax.set_xticks(ticks, [f"t-{i}" for i in lags.lag.iloc[ticks]], rotation=45, ha="right")
    ax.set(ylabel="Mean |SHAP| summed over features", xlim=(-0.6, len(lags) - 0.4))
    ax.grid(False, axis="x")
    return fig


def _heatmap(matrix, signed, title=None):
    fig = figure(max(6, 0.57 * len(matrix.columns) + 1.5), min(8, max(4, 0.33 * len(matrix) + 1.3)))
    ax = fig.subplots()
    ax.grid(False)
    limit = np.abs(matrix.to_numpy()).max() or 1
    im = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        cmap=SIGNED if signed else ABSOLUTE,
        vmin=-limit if signed else 0,
        vmax=limit,
    )
    ax.set_xticks(
        range(len(matrix.columns)),
        [short_label(c) for c in matrix.columns],
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    ticks = _ticks(len(matrix))
    ax.set_yticks(ticks, [f"t-{lag}" for lag in matrix.index[ticks]])
    ax.set(xlabel="Feature", ylabel="Input lag")
    if title:
        ax.set_title(title)
    label = "SHAP value" if title else "Mean SHAP" if signed else "Mean |SHAP|"
    fig.colorbar(im, ax=ax, shrink=0.85, label=label)
    return fig


@styled
def plot_shap_heatmap(table, *, signed=False, top=16):
    features, _, absolute, means = summarize_shap(table)
    return _heatmap((means if signed else absolute)[features.feature.head(top)], signed)


@styled
def plot_shap_local(table, window=None, top=16):
    """window 对应原测试集的窗口序号，默认使用首个已解释窗口。"""
    window = table.window.iloc[0] if window is None else window
    t = table[table.window == window]
    if t.empty:
        raise ValueError("该窗口未计算 SHAP 值。")
    matrix = t.pivot(index="lag", columns="feature", values="shap").sort_index(ascending=False)
    cols = matrix.abs().sum().nlargest(top).index
    return _heatmap(matrix[cols], True, f"Window {window}   ·   Lead {t.lead.iloc[0]}")


def _rank(table, top):
    return table.shap.abs().groupby([table.feature, table.lag]).mean().nlargest(top)


def _beeswarm(fig, ax, table, rank, seed):
    rng = np.random.default_rng(seed)
    labels = []
    for i, (feature, lag) in enumerate(rank.index[::-1]):
        values = table[(table.feature == feature) & (table.lag == lag)]
        x, c = values.shap.to_numpy(), values.input.to_numpy()
        low, high = np.percentile(c, [5, 95])
        fraction = np.clip((c - low) / (high - low), 0, 1) if high > low else np.full(len(c), 0.5)
        # 在相邻横坐标区间内向两侧堆叠重叠点，避免遮住重复值。
        bins = np.rint(55 * (x - x.min()) / (np.ptp(x) or 1))
        offset = np.zeros(len(x))
        for b in np.unique(bins):
            idx = rng.permutation(np.flatnonzero(bins == b))
            offset[idx] = np.arange(len(idx)) - (len(idx) - 1) / 2
        offset *= 0.32 / max(2, np.max(np.abs(offset)))
        ax.scatter(
            x, i + offset, c=fraction, s=18, alpha=0.85, cmap=SIGNED, vmin=0, vmax=1, edgecolors="none"
        )
        labels.append(f"{short_label(feature)} (t-{lag})")
    ax.set_yticks(range(len(labels)), labels)
    ax.set(ylim=(-0.6, len(labels) - 0.4), xlabel="SHAP value")
    ax.axvline(0, color="#777777", ls="--", lw=1.1, zorder=0)
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=SIGNED), ax=ax, shrink=0.72, label="Feature value"
    )
    cb.set_ticks([0, 1], labels=["Low", "High"])


@styled
def plot_shap_beeswarm(table, top=12, seed=42):
    rank = _rank(table, top)
    fig = figure(9, max(3, 0.4 * len(rank) + 1.1))
    _beeswarm(fig, fig.subplots(), table, rank, seed)
    return fig


def _smooth(ax, x, y, n_boot, rng):
    from statsmodels.nonparametric.smoothers_lowess import lowess

    if len(x) < 8 or len(np.unique(x)) < 5:
        return
    grid = np.linspace(x.min(), x.max(), 100)

    def fit(a, b):
        keys, ids = np.unique(a, return_inverse=True)
        mean = np.bincount(ids, weights=b) / np.bincount(ids)
        curve = lowess(
            mean, keys, frac=max(0.35, 3 / len(keys)), it=1, is_sorted=True, return_sorted=False
        )
        return np.interp(grid, keys, curve)

    if n_boot > 0 and len(x) >= 16:
        curves = []
        for _ in range(n_boot):
            ix = rng.integers(len(x), size=len(x))
            if len(np.unique(x[ix])) >= 4:
                curves.append(fit(x[ix], y[ix]))
        if curves:
            ax.fill_between(grid, *np.percentile(curves, [2.5, 97.5], axis=0), color=POS, alpha=0.18)
    ax.plot(grid, fit(x, y), color=POS, lw=1.8)


def _dependence(ax, x, y, name, n_boot, rng):
    ax.scatter(x, y, color=np.where(y >= 0, POS, NEG), s=20, alpha=0.74, edgecolors="none")
    ax.axhline(0, color=ZERO, ls="--", lw=1.1)
    ax.grid(True, linestyle="--", lw=0.65, color="#d9d9d9", alpha=0.48)
    ax.set(xlabel=name, ylabel="SHAP")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    _smooth(ax, x, y, n_boot, rng)


@styled
def plot_shap_dependence(table, top=6, *, n_boot=60, seed=42):
    """横轴为窗口内特征均值，纵轴为各滞后步贡献之和。"""
    cols = summarize_shap(table)[0].feature.head(top)
    ncols = min(2, len(cols))
    rows = (len(cols) + ncols - 1) // ncols
    fig = figure(5 * ncols, 2.9 * rows)
    axes = fig.subplots(rows, ncols, squeeze=False).ravel()
    rng = np.random.default_rng(seed)
    for ax, col in zip(axes, cols):
        t = table[table.feature == col].groupby("window")
        _dependence(
            ax,
            t.input.mean().to_numpy(),
            t.shap.sum().to_numpy(),
            f"{short_label(col)} (mean)",
            n_boot,
            rng,
        )
    for ax in axes[len(cols) :]:
        ax.remove()
    return fig


@styled
def plot_shap_summary(table, top=10, *, n_boot=60, seed=42):
    """将特征与滞后步的蜂群图和对应输入的依赖关系并排显示。"""
    rank = _rank(table, top)
    n = min(6, len(rank))
    rows, cols = (n + 1) // 2, min(n, 2)
    fig = figure(14, max(4, 2.8 * rows))
    grid = fig.add_gridspec(rows, 1 + cols, width_ratios=[2.2] + [1] * cols)
    _beeswarm(fig, fig.add_subplot(grid[:, 0]), table, rank, seed)
    rng = np.random.default_rng(seed)
    for i, (feature, lag) in enumerate(rank.index[:n]):
        t = table[(table.feature == feature) & (table.lag == lag)]
        ax = fig.add_subplot(grid[i // cols, i % cols + 1])
        _dependence(
            ax, t.input.to_numpy(), t.shap.to_numpy(), f"{short_label(feature)} (t-{lag})", n_boot, rng
        )
    return fig
