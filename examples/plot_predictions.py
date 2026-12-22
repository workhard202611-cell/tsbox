"""用两组已对齐的一维预测值画图，无需训练模型或读取数据文件。"""

from pathlib import Path

import numpy as np

from tsbox.plots import plot_forecast, plot_scatter


def main():
    rng = np.random.default_rng(2026)
    period = 24
    t = np.arange(5 * period)
    signal = 23 + 6 * np.sin(2 * np.pi * t / period)
    actual = signal + rng.normal(0, 0.6, len(t))
    # 每个小时分别用上一小时和前一天同时刻的观测作一步预测。
    truth = actual[period:]
    forecasts = {"Persistence": actual[period - 1 : -1], "Seasonal": actual[:-period]}
    folder = Path("results") / "plots"
    folder.mkdir(parents=True, exist_ok=True)
    curve = plot_forecast(truth, forecasts, target="Power (MW)")
    curve.axes[0].margins(y=0.16)
    for name, fig in [("forecast", curve), ("scatter", plot_scatter(truth, forecasts))]:
        path = folder / f"{name}.png"
        fig.savefig(path, dpi=180)
        fig.clear()
        print(path)


if __name__ == "__main__":
    main()
