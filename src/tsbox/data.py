"""按时间先划分标签范围，再在各段构造只含历史的窗口。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .io.paths import data_root


@dataclass
class Windows:
    x: torch.Tensor
    y: torch.Tensor
    starts: np.ndarray  # 第一个待预测点的行号


@dataclass
class Prepared:
    frame: pd.DataFrame
    mean: pd.Series
    std: pd.Series
    train: Windows
    val: Windows
    test: Windows
    train_series: np.ndarray
    latest: torch.Tensor
    future_index: pd.Index
    split: tuple[int, int]
    inputs: list[str]
    missing: tuple
    graph_x: torch.Tensor | None = None

    def restore(self, y):
        return np.asarray(y, dtype=np.float64) * self.std.iloc[-1] + self.mean.iloc[-1]

    def observed(self, windows):
        # 直接取原表，避免 float32 反标准化把真实零值变成极小非零数而污染 MAPE。
        rows = windows.starts[:, None] + np.arange(windows.y.shape[1])
        return self.frame.iloc[:, -1].to_numpy(dtype=float, na_value=np.nan)[rows]


def demo_data(n=720):
    """不依赖原始数据的小时级示例，包含昼夜周期、慢趋势和两个历史变量。"""
    rng = np.random.default_rng(2026)
    t = np.arange(n)
    phase = 2 * np.pi * t / 24
    temp = 18 + 7 * np.sin(phase - 1.4) + rng.normal(0, 0.8, n)
    wind = 5 + 2 * np.cos(phase / 3) + rng.normal(0, 0.6, n)
    demand = (
        45
        + 0.012 * t
        + 8 * np.sin(phase - 1)
        + 2 * np.cos(2 * phase)
        + 1.2 * np.pad(wind, (2, 0), mode="edge")[:n]
        + 0.3 * temp
        + rng.normal(0, 1, n)
    )
    return pd.DataFrame(
        {"temperature": temp, "wind": wind, "demand": demand},
        index=pd.date_range("2025-01-01", periods=n, freq="h", name="time"),
    )


def _read(data, target, time, missing, sheet):
    if data is None or (isinstance(data, str) and data == "demo"):
        df = demo_data()
    elif isinstance(data, (str, Path)):
        if data in ("wind", "pv", "solar"):
            path = data_root() / f"{data}.xlsx"
            if data in ("wind", "solar"):
                target = target or "Power (MW)"
                time = time or "Time(year-month-day h:m:s)"
                missing = [*missing, -99]
            else:
                target = target or "PV_output"
        else:
            path = Path(data).expanduser()
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path, encoding="utf-8-sig")
        elif path.suffix.lower() == ".xlsx":
            df = pd.read_excel(path, sheet_name=sheet)
        else:
            raise ValueError("请选择 UTF-8 CSV、XLSX，或传入 DataFrame 和一维序列。")
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    elif isinstance(data, pd.Series):
        df = data.to_frame(name=target or data.name or "target")
    else:
        df = pd.DataFrame({target or "target": np.asarray(data)})
    df.columns = [str(c).strip() for c in df]
    if df.columns.has_duplicates:
        raise ValueError("存在重名列，请检查表头和空格。")
    if time is not None:
        if time not in df:
            raise ValueError(f"找不到时间列 {time}。")
        values = df.pop(time)
        if not pd.api.types.is_numeric_dtype(values):
            values = pd.to_datetime(values, errors="raise")
        df.index = pd.Index(values)
    elif not isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index(drop=True)
    if df.index.hasnans or df.index.has_duplicates:
        raise ValueError("时间列有缺失或重复。")
    df = df.sort_index()
    if df.shape[1] == 0:
        raise ValueError("请提供至少一列数值目标。")
    target = target or df.columns[-1]
    if target not in df:
        raise ValueError(f"找不到目标列 {target}，可选 {list(df)}。")
    numeric = df.apply(pd.to_numeric, errors="coerce").replace([*missing, np.inf, -np.inf], np.nan)
    if isinstance(data, str) and data == "solar":
        if "Relative humidity (%)" in numeric:
            humidity = numeric["Relative humidity (%)"]
            numeric["Relative humidity (%)"] = humidity.where(humidity.between(0, 100))
        radiation = [c for c in numeric if "irradiance" in c]
        numeric[radiation] = numeric[radiation].clip(lower=0)
    return numeric, target, tuple(dict.fromkeys(missing))


def _future(index, horizon):
    if isinstance(index, pd.DatetimeIndex):
        freq = pd.infer_freq(index)
        if freq is None:
            raise ValueError("时间间隔不规则，请先按固定频率补齐时间行。")
        return pd.date_range(index[-1], periods=horizon + 1, freq=freq)[1:]
    gaps = np.diff(index.to_numpy())
    if not np.allclose(gaps, gaps[0]):
        raise ValueError("时间间隔不规则，请检查时间列。")
    return pd.Index(index[-1] + gaps[0] * np.arange(1, horizon + 1))


def prepare(
    data="demo",
    *,
    target=None,
    time=None,
    features="all",
    seq_len=96,
    pred_len=8,
    stride=1,
    train_ratio=0.7,
    val_ratio=0.1,
    missing=(),
    sheet=0,
    calendar=False,
    reduction=None,
    components=2,
    decomposition=None,
    modes=3,
    seed=2026,
):
    """输入目标固定在最后一列。验证、测试允许使用起报前已观测到的上一段历史。"""
    if not all(isinstance(n, int) and n > 0 for n in (seq_len, pred_len, stride)) or seq_len < 2:
        raise ValueError("历史长度至少 2，预测步数和步长为正整数。")
    if not 0 < train_ratio < train_ratio + val_ratio < 1:
        raise ValueError("训练和验证比例须为正且合计小于 1。")
    df, target, missing = _read(data, target, time, missing, sheet)
    a = int(round(len(df) * train_ratio, 10))
    b = int(round(len(df) * (train_ratio + val_ratio), 10))
    if min(a - seq_len, b - a, len(df) - b) < pred_len:
        raise ValueError(f"{len(df)} 行不足以构造三段窗口，请缩短 seq_len 或 pred_len。")
    future_index = _future(df.index, pred_len)
    if isinstance(features, str):
        if features != "all":
            raise ValueError("features 请传列名列表、[] 或 'all'。")
        features = df.columns[df.iloc[:a].notna().any()]
    columns = list(dict.fromkeys(c for c in features if c != target)) + [target]
    if set(columns) - set(df):
        raise ValueError(f"找不到输入列 {set(columns) - set(df)}。")
    df = df[columns].copy()
    if calendar:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("日历特征需要日期时间列或 DatetimeIndex。")
        day = (df.index.hour * 60 + df.index.minute) / 1440
        year = df.index.dayofyear / 366
        for prefix, cycle in (("time_of_day", day), ("day_of_year", year)):
            for suffix, func in (("sin", np.sin), ("cos", np.cos)):
                df.insert(len(df.columns) - 1, f"{prefix}_{suffix}", func(2 * np.pi * cycle))
    train = df.iloc[:a]
    mean, std = train.mean(), train.std(ddof=0)
    if not np.isfinite(mean).all() or std[target] == 0:
        raise ValueError("请检查训练段是否有全空列，或目标列为常数。")
    std = std.replace(0, 1)
    z = (df - mean) / std
    # 先保留未经填充的标签。输入最多沿用前 4 步的观测值。
    history = z.ffill(limit=4)
    if reduction:
        from .features import reduce_features

        history = reduce_features(history, z[target], a, reduction, components, seed)
    inputs = history.columns.tolist()
    if decomposition:
        from .features import add_components

        if not 1 <= modes <= seq_len // 2:
            raise ValueError("分解数量 modes 应在 1 到历史长度的一半之间。")
        inputs[-1:-1] = [f"{decomposition}_{i + 1}" for i in range(modes)] + [
            f"{decomposition}_residual"
        ]
    values = torch.tensor(history.to_numpy(dtype=np.float32, na_value=np.nan))
    labels = torch.tensor(z[target].to_numpy(dtype=np.float32, na_value=np.nan))
    x_windows = values.unfold(0, seq_len, 1).transpose(1, 2)
    y_windows = labels.unfold(0, pred_len, 1)
    bad = np.r_[0, history.isna().any(axis=1).to_numpy().cumsum()]

    def transform(x):
        return add_components(x, decomposition, modes, seed) if decomposition else x

    def windows(left, right, label):
        starts = np.arange(max(left, seq_len), right - pred_len + 1, stride)
        keep = (bad[starts] == bad[starts - seq_len]) & torch.isfinite(y_windows[starts]).all(1).numpy()
        starts = starts[keep]
        if not len(starts):
            raise ValueError(f"{label}段没有完整窗口，请检查输入列和缺失值。")
        return Windows(transform(x_windows[starts - seq_len]), y_windows[starts], starts)

    return Prepared(
        df,
        mean,
        std,
        windows(0, a, "训练"),
        windows(a, b, "验证"),
        windows(b, len(df), "测试"),
        history[target].iloc[:a].to_numpy(dtype=float),
        transform(values[-seq_len:].unsqueeze(0)),
        future_index,
        (a, b),
        inputs,
        missing,
        None if decomposition else values[:a],
    )
