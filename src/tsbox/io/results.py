"""读取外部 MATLAB 预测结果，或直接比较已对齐的一维预测数组。"""

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from tsbox.metrics import score_table
from tsbox.plots import (
    plot_forecast,
    plot_metrics,
    plot_radar,
    plot_residuals,
    plot_scatter,
    plot_taylor,
)


def read_mtpredict(files, column=-1):
    """files 为 {模型名: 路径或二进制文件对象}。column 从 1 开始，-1 选各表末列。"""
    truth, predictions = None, {}
    if column == 0 or column < -1:
        raise ValueError("column 从 1 开始，或者用 -1 选末列。")
    j = column - 1 if column > 0 else -1
    for name, file in files.items():
        raw = loadmat(file, variable_names=["data_Oriny_prey"], struct_as_record=False)
        if "data_Oriny_prey" not in raw:
            raise ValueError(f"{name} 缺少 data_Oriny_prey。")
        content = raw["data_Oriny_prey"].item()
        y = np.asarray(content.test_y, dtype=float)
        p = np.asarray(content.y_test_predict, dtype=float)
        if y.shape != p.shape or y.ndim != 2 or j >= y.shape[1]:
            raise ValueError(f"{name} 中实测和预测的形状或列号不匹配。")
        if truth is not None and (truth.shape != y[:, j].shape or not np.allclose(truth, y[:, j])):
            raise ValueError(f"{name} 的实测值或行序不一致，不能直接对比。")
        truth, predictions[name] = y[:, j], p[:, j]
    if not predictions:
        raise ValueError("没有找到 MTpredict 预测文件。")
    return truth, predictions


def compare(truth, predictions, folder, *, times=None, target="Value"):
    """对已对齐的单列结果评分、分页出图。多列数据可按提前步分别调用。"""
    scores = score_table(truth, predictions)
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"请选择新的输出目录，{folder} 非空。")
    folder.mkdir(parents=True, exist_ok=True)
    scores.to_csv(folder / "metrics.csv", encoding="utf-8-sig")
    names = list(predictions)
    for i in range(0, len(names), 6):
        page = {k: predictions[k] for k in names[i : i + 6]}
        charts = {
            "forecast": plot_forecast(truth, page, target=target, times=times, count=len(truth)),
            "metrics": plot_metrics(truth, page),
            "scatter": plot_scatter(truth, page),
            "residuals": plot_residuals(truth, page),
        }
        if len(page) > 1:
            charts["radar"] = plot_radar(truth, page)
        if np.std(truth) > 0 and all(np.std(p) > 0 for p in page.values()):
            charts["taylor"] = plot_taylor(truth, page)
        for key, fig in charts.items():
            fig.savefig(folder / f"{i // 6 + 1:02d}_{key}.png", dpi=160)
            fig.clear()
    return scores
