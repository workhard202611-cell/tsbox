"""用两组已对齐的一维预测值画图，无需训练模型或读取数据文件。"""

from pathlib import Path

import numpy as np

from tsbox.plots import plot_forecast, plot_scatter


def main():
    rng = np.random.default_rng(2026)
    t = np.arange(96)
    signal = 23 + 6 * np.sin(2 * np.pi * t / 24)
    actual = signal + rng.normal(0, 0.6, len(t))
    forecasts = {"Persistence": actual[:-1], "Seasonal": signal[1:]}
    truth = actual[1:]
    folder = Path("results") / "plots"
    folder.mkdir(parents=True, exist_ok=True)
    for name, fig in [
        ("forecast", plot_forecast(truth, forecasts, target="Power (MW)")),
        ("scatter", plot_scatter(truth, forecasts)),
    ]:
        path = folder / f"{name}.png"
        fig.savefig(path, dpi=180)
        fig.clear()
        print(path)


if __name__ == "__main__":
    main()
