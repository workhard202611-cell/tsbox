"""原 Notebook 的混合刻度雷达图和 MTpredict 对比图。"""

from math import ceil

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter, map_coordinates

from ..metrics import score_table
from .common import INK, colors, figure, label, legend, styled, vectors


@styled
def plot_metrics(truth, predictions):
    y, preds = vectors(truth, predictions)
    scores = score_table(y, preds).loc[list(preds), ["MAE", "RMSE"]]
    # MTpredict 中 get_muti_color(1, n) 的分组色表。
    palette = LinearSegmentedColormap.from_list(
        "LvyColor",
        [
            "#f0e1da",
            "#cfd7d6",
            "#adcdd2",
            "#9cc3c5",
            "#a7b7aa",
            "#b1ab8e",
            "#9ba79e",
            "#7aa5bb",
            "#60a0cb",
            "#6290ac",
            "#657f8a",
            "#556877",
        ],
    )
    fig = figure(6.6, 3.75)
    ax = fig.subplots()
    ax.grid(False)
    width = 0.8 / len(scores)
    for i, (name, row) in enumerate(scores.iterrows()):
        x = np.arange(2) + width * (i - (len(scores) - 1) / 2)
        ax.bar(
            x,
            row,
            width=width * 0.88,
            color=palette(i / max(len(scores) - 1, 1)),
            edgecolor=(0.7353, 0.7314, 0.7431),
            lw=1.2,
            label=label(name),
        )
    ax.axvline(0.5, ymax=0.70, ls="--", color="0.3", lw=1.2)
    ax.set_xticks([0, 1], scores.columns)
    ax.tick_params(labelsize=12)
    ax.spines[["left", "bottom"]].set_linewidth(2)
    ax.set_ylim(0, max(scores.to_numpy().max(), 1e-9) * (1.13 + 0.14 * ceil(len(scores) / 3)))
    legend(ax, frameon=False, loc="upper center")
    return fig


@styled
def plot_radar(truth, predictions):
    """每一轴使用原单位标刻度。误差从内向外递减，R² 从内向外递增。"""
    y, preds = vectors(truth, predictions)
    keys = ["MAE", "RMSE", "R2", "MedAE", "P90AE"]
    scores = score_table(y, preds).loc[list(preds), keys].dropna(axis=1)
    scores.rename(columns={"R2": "R²", "P90AE": "P90 AE"}, inplace=True)
    angles = np.linspace(0, 2 * np.pi, len(scores.columns), endpoint=False)
    rings = ["#c6e4df", "#f9dcc0", "#d7d8ef", "#f7d4dd", "#c9e2f3"]
    fig = figure(7.2, 7.2)
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set(ylim=(0, 1.185), xticks=[], yticks=[])
    ax.spines["polar"].set_visible(False)
    ax.grid(False)
    theta = np.linspace(0, 2 * np.pi, 361)
    grid = dict(color="#888888", ls=(0, (2, 2)), lw=0.55, alpha=0.65)
    levels = np.arange(0.25, 1.01, 0.25)
    for r in levels:
        ax.plot(theta, np.full_like(theta, r), **grid)
    for angle, color, (metric, values) in zip(angles, rings, scores.items()):
        lo, hi = values.min(), values.max()
        pad = max((hi - lo) * 0.45, abs(hi) * 0.04, 1e-8)
        start, end = (lo - pad, min(1, hi + pad)) if metric == "R²" else (hi + pad, max(0, lo - pad))
        scores[metric] = (values - start) / (end - start)
        ax.plot([angle, angle], [0, 1], **grid)
        ax.bar(
            angle,
            0.14,
            width=2 * np.pi / len(angles) * 0.985,
            bottom=1.005,
            color=color,
            edgecolor="white",
            lw=0.7,
        )
        ax.text(
            angle,
            1.075,
            metric,
            rotation=(-np.degrees(angle) + 90) % 180 - 90,
            ha="center",
            va="center",
            fontsize=11,
            weight="bold",
        )
        ha = "left" if np.sin(angle) > 0.2 else "right" if np.sin(angle) < -0.2 else "center"
        for r in levels:
            value = start + r * (end - start)
            ax.text(
                angle,
                min(r, 0.94),
                f"{value:.3g}",
                ha=ha,
                va="center",
                fontsize=9,
                zorder=5,
                bbox=dict(fc="white", alpha=0.78, ec="none", pad=0.25) if r == 1 else None,
            )
    palette = colors(preds)
    styles = ["-", "--", "-.", ":", "-", "--", "-."]
    markers = ["o", "s", "^", "D", "P", "v", "X"]
    for i, (name, row) in enumerate(scores.iterrows()):
        x, r = np.r_[angles, angles[0]], np.r_[row.to_numpy(), row.iloc[0]]
        ax.plot(
            x,
            r,
            ls=styles[i % 7],
            marker=markers[i % 7],
            ms=4.5,
            mec="white",
            mew=0.45,
            lw=1.8,
            color=palette[name],
            label=label(name),
        )
        ax.fill(x, r, color=palette[name], alpha=0.055)
    legend(ax, min(4, len(scores)), loc="lower center", bbox_to_anchor=(0.5, -0.15), frameon=False)
    return fig


@styled
def plot_taylor(truth, predictions):
    """横向参考点为实测。半径是标准差比，夹角对应相关系数，虚线是中心化 RMSE 比。"""
    y, preds = vectors(truth, predictions)
    ref = y.std()
    if ref == 0:
        raise ValueError("实测为常数，无法计算泰勒图。")
    stats = {
        k: (p.std() / ref, np.corrcoef(y.ravel(), p.ravel())[0, 1])
        for k, p in preds.items()
        if p.std() > 0
    }
    if not stats:
        raise ValueError("所有预测均为常数，相关系数无定义。")
    half = any(c < 0 for _, c in stats.values())
    end = np.pi if half else np.pi / 2
    rmax = 1.2 * max([1] + [s for s, _ in stats.values()])
    theta, r = np.meshgrid(np.linspace(0, end, 151), np.linspace(0, rmax, 151))
    distance = np.sqrt(np.maximum(0, 1 + r**2 - 2 * r * np.cos(theta)))
    fig = figure(9.2, 5.8 if half else 6.4)
    ax = fig.add_subplot(projection="polar")
    ax.set_thetamax(np.degrees(end))
    ticks = [1, 0.99, 0.95, 0.9, 0.8, 0.6, 0.4, 0.2, 0]
    if half:
        ticks += [-0.2, -0.4, -0.6, -0.8, -0.95, -1]
    ax.set_xticks(np.arccos(ticks), [f"{v:g}" for v in ticks], fontsize=8)
    ax.set_ylim(0, rmax)
    ax.set_rlabel_position(0)
    ax.tick_params(axis="y", labelsize=8)
    ax.xaxis.grid(True, color="0.8", alpha=1, linewidth=0.5)
    ax.yaxis.grid(True, color="black", alpha=0.85, linewidth=0.5)
    contours = ax.contour(
        theta, r, distance, levels=5, colors=["0.45"], linewidths=0.65, linestyles="--"
    )
    ax.clabel(contours, fontsize=8, fmt="%g")
    ax.plot(0, 1, "*", color=INK, markersize=13, label="Reference", clip_on=False)
    palette = colors(preds)
    for i, (name, (scale, corr)) in enumerate(stats.items()):
        ax.plot(
            np.arccos(np.clip(corr, -1, 1)),
            scale,
            ["s", "o", "p", "^", "v", "D"][i % 6],
            color=palette[name],
            markeredgecolor="white",
            ms=9,
            label=label(name),
            clip_on=False,
        )
    ax.set_ylabel("Standard deviation (normalized)", labelpad=18, fontsize=12)
    ax.text(
        0.50 if half else 0.80,
        0.84 if half else 0.80,
        "Correlation",
        transform=ax.transAxes,
        rotation=0 if half else -45,
        ha="center",
        va="center",
        fontsize=12,
    )
    legend(ax, loc="upper center", bbox_to_anchor=(0.5, 0.18 if half else -0.06), frameon=False)
    return fig


@styled
def plot_scatter(truth, predictions):
    """MTpredict 实测与预测密度散点图。虚线为预测值对实测值的线性拟合。"""
    y, preds = vectors(truth, predictions)
    scores = score_table(y, preds)
    cols = 2 if len(preds) == 4 else min(3, len(preds))
    rows = ceil(len(preds) / cols)
    fig = figure(4.2 * cols, 3.65 * rows)
    axes = fig.subplots(rows, cols, squeeze=False).ravel()
    cmap = LinearSegmentedColormap.from_list(
        "parula", ["#352a87", "#0f5cdd", "#1489d2", "#06a7a6", "#87be77", "#f3b735", "#f9fa0e"]
    )
    x = y.ravel()
    for ax, (name, pred) in zip(axes, preds.items()):
        ax.grid(False)
        p = pred.ravel()
        counts, xedges, yedges = np.histogram2d(x, p, bins=50)
        # 在 50×50 网格上估计局部密度，再插值回原始点。
        dx, dy = xedges[1] - xedges[0], yedges[1] - yedges[0]
        sigma = np.array([x.std() / dx, p.std() / dy]) * len(x) ** (-1 / 6)
        density = gaussian_filter(counts, sigma=np.maximum(sigma, 0.5), mode="constant")
        z = map_coordinates(
            density, [(x - xedges[0]) / dx - 0.5, (p - yedges[0]) / dy - 0.5], order=1, mode="nearest"
        )
        ax.scatter(x, p, s=35, c=z, cmap=cmap, alpha=0.5, edgecolors="none")
        title = label(name)
        if np.ptp(x) > 0:
            fit = np.polyfit(x, p, 1)
            ends = np.array([x.min(), x.max()])
            ax.plot(ends, np.polyval(fit, ends), "--", lw=1.2, color="#d95319")
            title += f"   R² = {scores.loc[name, 'R2']:.4f}"
        ax.set(xlabel="true", ylabel="predict")
        ax.set_title(title, fontsize=10 if len(title) > 25 else 12)
        ax.spines[["left", "bottom"]].set_linewidth(1.5)
    for ax in axes[len(preds) :]:
        ax.remove()
    return fig


@styled
def plot_residuals(truth, predictions):
    y, preds = vectors(truth, predictions)
    palette = colors(preds)
    fig = figure(10, 2.1 + 0.64 * len(preds))
    ax = fig.subplots()
    for i, (name, pred) in enumerate(preds.items()):
        diff = (pred - y).ravel()
        if np.ptp(diff) > 1e-10:
            parts = ax.violinplot(
                [diff], positions=[i], vert=False, widths=0.75, showextrema=False, points=100
            )
            for body in parts["bodies"]:
                body.set_facecolor(palette[name])
                body.set_edgecolor("black")
                body.set_alpha(0.55)
        q1, median, q3 = np.quantile(diff, [0.25, 0.5, 0.75])
        ax.plot([q1, q3], [i, i], color=palette[name], lw=4, solid_capstyle="round")
        ax.scatter(median, i, s=25, color=INK, edgecolor="white", zorder=3)
    ax.set_yticks(range(len(preds)), [label(n) for n in preds])
    ax.invert_yaxis()
    ax.axvline(0, linestyle="--", color="0.4", lw=1.0)
    ax.set_xlabel("Prediction error")
    ax.grid(False)
    return fig


@styled
def plot_error_map(truth, prediction, *, name="Forecast", count=180):
    y, preds = vectors(truth, {name: prediction})
    diff = (preds[name] - y)[:count].T
    limit = max(np.max(np.abs(diff)), 1e-8)
    fig = figure(10.7, 4.6)
    ax = fig.subplots()
    ax.grid(False)
    chart = ax.imshow(
        diff,
        interpolation="nearest",
        aspect="auto",
        origin="lower",
        extent=(-0.5, diff.shape[1] - 0.5, 0.5, diff.shape[0] + 0.5),
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
    )
    ax.set(title=label(name), xlabel="Test window", ylabel="Forecast step")
    if diff.shape[0] < 16:
        ax.set_yticks(np.arange(1, diff.shape[0] + 1))
    fig.colorbar(chart, ax=ax, label="Prediction error", shrink=0.9)
    return fig
