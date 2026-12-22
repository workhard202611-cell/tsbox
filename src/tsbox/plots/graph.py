"""训练段的特征图与有符号变量关系。"""

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

from .common import figure, short_label, styled


def _matrix(values, features):
    a = np.asarray(values, dtype=float)
    if not len(features) or a.shape != (len(features), len(features)) or not np.isfinite(a).all():
        raise ValueError("需要与特征数量一致的有限方阵。")
    return a


def _heatmap(a, features, signed):
    names = [short_label(f) for f in features]
    n = len(names)
    size = max(4, n * 0.53 + 1.4)
    fig = figure(size + 1.2, size)
    ax = fig.subplots()
    ax.grid(False)
    im = ax.imshow(a, cmap="RdBu_r" if signed else "Blues", vmin=-1 if signed else 0, vmax=1)
    ax.set(xticks=range(n), yticks=range(n), yticklabels=names)
    ax.set_xticklabels(names, rotation=45, ha="right", rotation_mode="anchor")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson correlation" if signed else "Edge weight")
    if n <= 18:
        for i, j in np.ndindex(a.shape):
            value = a[i, j]
            if np.isfinite(value):
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if abs(value) > 0.55 else "#111827",
                )
    return fig


@styled
def plot_adjacency(adjacency, features):
    return _heatmap(_matrix(adjacency, features), features, False)


@styled
def plot_relation_heatmap(relation, features, adjacency=None):
    """提供邻接矩阵时只显示保留的边和对角线。"""
    a = _matrix(relation, features)
    if adjacency is not None:
        mask = (_matrix(adjacency, features) > 0) | np.eye(len(features), dtype=bool)
        a = np.where(mask, a, np.nan)
    return _heatmap(a, features, True)


@styled
def plot_feature_network(adjacency, features, relation=None):
    a = _matrix(adjacency, features)
    r = _matrix(relation, features) if relation is not None else a
    n = len(a)
    size = max(5.6, 0.36 * n)
    fig = figure(size + 2.1, size)
    ax = fig.subplots()
    ax.set_axis_off()
    ax.set_aspect("equal")
    theta = np.pi / 2 - np.arange(n) * 2 * np.pi / n
    xy = np.column_stack([np.cos(theta), np.sin(theta)]) if n > 1 else np.zeros((1, 2))
    cmap = LinearSegmentedColormap.from_list("relation", ["#a484c2", "#f7f2ef", "#6c9b7a"])
    colors = ScalarMappable(norm=Normalize(-1, 1), cmap=cmap)
    for i, j in zip(*np.triu_indices(n, 1)):
        if a[i, j] > 0:
            ax.plot(*xy[[i, j]].T, lw=0.6 + 3.5 * a[i, j], color=colors.to_rgba(r[i, j]), zorder=1)
    ax.scatter(*xy.T, s=280, c="#F3F6F9", edgecolors="#8E999E", zorder=2)
    for name, (x, y) in zip(features, xy):
        ha = "center" if abs(x) < 0.1 else "left" if x > 0 else "right"
        ax.text(
            1.12 * x, 1.12 * y if n > 1 else 0.18, short_label(name), color="#424445", ha=ha, va="center"
        )
    ax.set(xlim=(-1.68, 1.68), ylim=(-1.24, 1.24))
    if relation is not None and n > 1:
        fig.colorbar(colors, ax=ax, label="Pearson correlation", shrink=0.65, fraction=0.03, pad=0.015)
    return fig
