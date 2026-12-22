"""轴承分类的混淆矩阵与增量任务准确率。"""

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix

from .common import figure, styled

PALETTE = ("#648F89", "#B58C79", "#879BAC", "#96B5AA", "#496E68", "#947463")


@styled
def plot_confusion(truth, prediction, classes, name=""):
    """行是真实类别，按行归一化，同时标出样本数。"""
    counts = confusion_matrix(truth, prediction, labels=classes)
    ratio = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    cmap = LinearSegmentedColormap.from_list(
        "jnu", ["#FFFFFF", "#EBF1EE", "#D3E2D9", "#96B5AA", "#648F89", "#3B625C"]
    )
    n = len(classes)
    size = max(5, 0.85 * n)
    fig = figure(size + 1, size)
    ax = fig.subplots()
    ax.grid(False)
    im = ax.imshow(ratio, cmap=cmap, vmin=0, vmax=1)
    for i, j in np.ndindex(counts.shape):
        ax.text(
            j,
            i,
            f"{counts[i, j]}\n{ratio[i, j]:.1%}",
            ha="center",
            va="center",
            color="white" if ratio[i, j] > 0.72 else "#344A48",
        )
    ax.set(
        xticks=range(n),
        yticks=range(n),
        xticklabels=classes,
        yticklabels=classes,
        xlabel="预测类别",
        ylabel="真实类别",
        title=name,
    )
    if max(len(str(s)) for s in classes) > 5:
        ax.tick_params(axis="x", labelrotation=35)
    fig.colorbar(im, ax=ax, shrink=0.8, label="样本占比")
    return fig


@styled
def plot_accuracy_matrix(matrix, name=""):
    """按训练阶段和测试任务展示准确率 (%)。未来任务留空。"""
    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("准确率矩阵应是方阵。")
    n = len(a)
    size = max(4.5, 0.75 * n)
    fig = figure(size + 1, size)
    ax = fig.subplots()
    ax.grid(False)
    cmap = colormaps["Blues"].with_extremes(bad="#F0F0F0")
    im = ax.imshow(np.ma.masked_invalid(a), cmap=cmap, vmin=0, vmax=100)
    for i, j in np.ndindex(a.shape):
        if np.isfinite(a[i, j]):
            ax.text(
                j,
                i,
                f"{a[i, j]:.1f}%",
                ha="center",
                va="center",
                color="white" if a[i, j] > 60 else "black",
            )
    ax.set(
        xticks=range(n),
        yticks=range(n),
        xticklabels=range(1, n + 1),
        yticklabels=range(1, n + 1),
        xlabel="测试任务",
        ylabel="训练阶段",
        title=name,
    )
    fig.colorbar(im, ax=ax, shrink=0.8, label="准确率 (%)")
    return fig


@styled
def plot_samples(data, max_channels=3):
    """按类别展示训练集首条样本，横轴为窗口内时间步。"""
    n = len(data.classes)
    fig = figure(10, 2 * n)
    axes = fig.subplots(n, 1, squeeze=False, sharex=True)[:, 0]
    count = min(data.train.x.shape[-1], max_channels)
    for i, ax in enumerate(axes):
        sample = data.train.x[data.train.y == i][0]
        for j in range(count):
            ax.plot(sample[:, j], color=PALETTE[j % len(PALETTE)], lw=1, label=f"通道 {j}")
        ax.set(ylabel="幅值", title=data.classes[i])
    if count > 1:
        axes[0].legend(loc="upper right", ncol=count)
    axes[-1].set_xlabel("窗内时间步")
    return fig


@styled
def plot_spectrum(data, channel=0, sample_rate=None):
    """对每条样本去均值后取幅度谱，再按类别平均。提供真实采样率时换算为 Hz。"""
    x = data.train.x.numpy()
    if not 0 <= channel < x.shape[-1] or (sample_rate is not None and sample_rate <= 0):
        raise ValueError("通道下标越界或采样率非正。")
    fig = figure(10, 3.5)
    ax = fig.subplots()
    t = x.shape[1]
    freq = np.fft.rfftfreq(t, d=1 / sample_rate) if sample_rate else np.arange(t // 2 + 1)
    for i, name in enumerate(data.classes):
        values = x[data.train.y.numpy() == i, :, channel]
        magnitude = np.abs(np.fft.rfft(values - values.mean(axis=1, keepdims=True))) / t
        ax.plot(freq, magnitude.mean(0), color=PALETTE[i % len(PALETTE)], lw=1.1, label=name)
    ax.set(xlabel="频率 (Hz)" if sample_rate else "周期/窗", ylabel="平均频谱幅值")
    ax.legend(ncol=min(len(data.classes), 4))
    return fig


@styled
def plot_classification_radar(scores):
    """每组最多四个模型，所有轴使用统一的 0 至 1 刻度。"""
    metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    names = ["Accuracy", "Precision", "Recall", "Macro-F1"]
    rings = ["#D3E2D9", "#E4ECE7", "#E7D6C7", "#DCE4EB"]
    angles = np.arange(4) * np.pi / 2
    groups = (len(scores) + 3) // 4
    cols, rows = min(groups, 2), (groups + 1) // 2
    fig = figure(5.6 * cols, 6.2 * rows)
    for group in range(groups):
        ax = fig.add_subplot(rows, cols, group + 1, projection="polar")
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set(
            ylim=(0, 1.18),
            xticks=angles,
            xticklabels=[],
            yticks=[0.25, 0.5, 0.75, 1.0],
            yticklabels=["0.25", "0.5", "0.75", "1"],
        )
        ax.set_rlabel_position(35)
        ax.spines["polar"].set_visible(False)
        ax.grid(True, color="#96B5AA", ls="--", lw=0.6, alpha=0.7)
        ax.bar(angles, 0.15, width=np.pi / 2 * 0.985, bottom=1.01, color=rings, edgecolor="white")
        for j, label in enumerate(names):
            ax.text(angles[j], 1.085, label, ha="center", va="center", rotation=90 if j % 2 else 0)
        part = scores.iloc[4 * group : 4 * group + 4]
        for i, (name, row) in enumerate(part.iterrows()):
            r = row[metrics].to_numpy()
            theta = np.r_[angles, angles[0]]
            ax.plot(
                theta,
                np.r_[r, r[0]],
                color=PALETTE[i],
                marker="os^D"[i],
                ms=4.7,
                lw=1.55,
                ls=["-", "--", "-.", ":"][i],
                label=name,
            )
            ax.fill(theta, np.r_[r, r[0]], color=PALETTE[i], alpha=0.045)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=2, frameon=False)
    return fig


@styled
def plot_incremental_comparison(stages):
    """比较已见任务的平均准确率和平均遗忘量。"""
    fig = figure(11, 3.8)
    axes = fig.subplots(1, 2)
    tasks = np.unique(stages.stage)
    for i, (name, rows) in enumerate(stages.groupby("strategy", sort=False)):
        style = dict(marker="o", label=name, color=PALETTE[i % len(PALETTE)])
        axes[0].plot(rows.stage, rows.mean_accuracy, **style)
        if len(tasks) > 2:
            axes[1].plot(rows.stage, rows.forgetting, **style)
    axes[0].set(ylabel="已见任务平均准确率 (%)", ylim=(-2, 102))
    axes[1].set_ylabel("平均遗忘 (百分点)")
    # 两阶段只有一个可计算的遗忘值，点图会将同值策略完全叠在一起。
    if len(tasks) == 2:
        final = stages[stages.stage == tasks[-1]]
        bars = axes[1].bar(final.strategy, final.forgetting, color=PALETTE[: len(final)], width=0.65)
        axes[1].bar_label(bars, fmt="%.2f", padding=3)
        axes[1].margins(y=0.15)
        axes[1].grid(False, axis="x")
        axes[1].set_xlabel("增量策略")
    for ax in axes[:1] if len(tasks) == 2 else axes:
        ax.set(xlabel="训练阶段", xticks=tasks)
        ax.legend(ncol=2)
    return fig
