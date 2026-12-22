"""原 power_forecast.ipynb 的绘图参数。只对当前 Figure 生效。"""

from functools import wraps
from itertools import cycle

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.figure import Figure

INK = "#172337"
TEAL = "#087f82"
ORANGE = "#d06625"
PALETTE = (TEAL, ORANGE, "#6555b2", "#b63965", "#3462ad", "#659331")
FONTS = {f.name for f in font_manager.fontManager.ttflist}
SERIF = next((n for n in ("Times New Roman", "Liberation Serif", "Times") if n in FONTS), "DejaVu Serif")
CJK = next(
    (
        n
        for n in (
            "SimSun",
            "STSong",
            "Noto Serif CJK SC",
            "Microsoft YaHei",
            "Noto Sans CJK SC",
            "PingFang SC",
            "SimHei",
        )
        if n in FONTS
    ),
    None,
)


def styled(func):
    @wraps(func)
    def draw(*args, **kwargs):
        with mpl.rc_context(
            {
                "font.family": [SERIF, CJK] if CJK else [SERIF],
                "font.size": 10,
                "font.weight": "normal",
                "axes.titlesize": "large",
                "axes.titleweight": "normal",
                "axes.titlelocation": "center",
                "axes.unicode_minus": False,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.spines.left": True,
                "axes.spines.bottom": True,
                "axes.grid": True,
                "axes.grid.axis": "both",
                "grid.alpha": 0.18,
                "grid.color": "#b0b0b0",
                "axes.edgecolor": "black",
                "axes.labelcolor": "black",
                "text.color": "black",
                "xtick.color": "black",
                "ytick.color": "black",
                "axes.facecolor": "white",
                "legend.frameon": True,
                "legend.loc": "best",
                "figure.facecolor": "white",
                "figure.dpi": 105,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
            }
        ):
            return func(*args, **kwargs)

    return draw


def figure(w=11, h=3.3):
    return Figure(figsize=(w, h), layout="constrained")


def label(name):
    return "Persistence" if name == "Naive" else name


def colors(names):
    palette = cycle(PALETTE)
    return {name: "#848c97" if name == "Naive" else next(palette) for name in names}


def legend(ax, n=3, **kwargs):
    names = ax.get_legend_handles_labels()[1]
    if max(map(len, names), default=0) > 22:
        n = min(n, 2)
    ax.legend(ncol=n, **kwargs)


def vectors(truth, predictions):
    """允许传 [N] 或 [N,H]。单个预测数组自动命名。"""
    y = np.asarray(truth, dtype=float)
    if not isinstance(predictions, dict):
        predictions = {"Forecast": predictions}
    preds = {name: np.asarray(p, dtype=float) for name, p in predictions.items()}
    if (
        not y.size
        or y.ndim not in (1, 2)
        or not preds
        or any(p.shape != y.shape for p in preds.values())
    ):
        raise ValueError("实测和各预测必须为相同的 [N] 或 [N,H]。")
    return y.reshape(len(y), -1), {name: p.reshape(len(y), -1) for name, p in preds.items()}


def time_values(times):
    """重读 CSV 后恢复时间坐标，让缺口和不等间距的观测保留真实位置。"""
    values = np.asarray(times)
    if values.dtype.kind in "OSU" and values.size and str(values.flat[0])[:1].isdigit():
        try:
            return pd.to_datetime(values.ravel()).to_numpy().reshape(values.shape)
        except (TypeError, ValueError):
            pass
    return values


def time_label(values):
    return "Target row" if np.asarray(values).dtype.kind in "iuf" else "Target time"


def short_label(col):
    col = str(col)
    if col.startswith("Wind speed at height of "):
        return col.split()[5] + "m speed"
    if col.startswith("Wind direction at height of "):
        return col.split()[5] + "m angle"
    if "wheel hub" in col:
        return "Hub speed" if "m/s" in col else "Hub angle"
    return {
        "Air temperature  (°C)": "Temp. (°C)",
        "Relative humidity (%)": "RH (%)",
        "Atmosphere (hpa)": "Air pressure",
        "Total solar irradiance (W/m2)": "Solar (W/m²)",
        "Direct normal irradiance (W/m2)": "DNI (W/m²)",
        "Global horizontal irradiance (W/m2)": "GHI (W/m²)",
        "time_of_day_sin": "Day sin",
        "time_of_day_cos": "Day cos",
        "day_of_year_sin": "Year sin",
        "day_of_year_cos": "Year cos",
    }.get(col, col)
