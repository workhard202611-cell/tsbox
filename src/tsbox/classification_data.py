"""保留 JNU 的转速/时间分块和归档数据的官方测试集。"""

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .catalog import canonical
from .io.paths import data_root

ARCHIVES = ("GunPoint", "ECG200", "Coffee", "BasicMotions", "Epilepsy", "NATOPS")
JNU = ("jnu", "jnu600", "jnu800", "jnu1000", "jnu600-standard")
JNU_LABELS = ("正常", "内圈故障", "外圈故障", "滚动体故障")


@dataclass
class Samples:
    x: torch.Tensor
    y: torch.Tensor


@dataclass
class ClassData:
    train: Samples
    val: Samples
    test: Samples
    classes: list[str]

    def standardized(self, mask=None):
        x = self.train.x if mask is None else self.train.x[mask]
        std, mean = torch.std_mean(x, (0, 1), correction=0)
        splits = [
            Samples((s.x - mean) / std.clamp_min(1e-8), s.y) for s in (self.train, self.val, self.test)
        ]
        return ClassData(*splits, self.classes)


def _demo(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(96) / 96
    out = []
    for n in (32, 8, 16):
        y = rng.permutation(np.repeat(np.arange(4), n))
        x = np.sin(2 * np.pi * (2 + 3 * y[:, None]) * t + rng.uniform(0, 2 * np.pi, (len(y), 1)))
        out.append((x[..., None] + 0.2 * rng.normal(size=(*x.shape, 1)), y))
    return out


def _archive(name, seed):
    from aeon.datasets import load_from_ts_file

    root = data_root() / "archives" / name
    x, y = load_from_ts_file(str(root / f"{name}_TRAIN.ts"))
    test = load_from_ts_file(str(root / f"{name}_TEST.ts"))
    n = max(len(np.unique(y)), int(np.ceil(len(y) * 0.2)))
    a, b = train_test_split(np.arange(len(y)), test_size=n, random_state=seed, stratify=y)
    return [(x[a], y[a]), (x[b], y[b]), test]


def _jnu(name):
    return data_root() / f"{name}.npz", "NTC" if name == "jnu" else "NCT"


def prepare_classification(
    data="demo", *, layout="NTC", limit_per_class=None, max_timepoints=None, seed=42
):
    """NPZ 必须含各自的 X_train/y_train、X_val/y_val、X_test/y_test。"""
    if layout not in {"NTC", "NCT"}:
        raise ValueError("layout 需要 NTC 或 NCT。")
    if (limit_per_class is not None and limit_per_class < 1) or (
        max_timepoints is not None and max_timepoints < 2
    ):
        raise ValueError("每类样本数需为正，序列至少保留两个时间步。")
    name = str(data).lower()
    if name == "demo":
        pairs, layout = _demo(seed), "NTC"
    elif name in {s.lower() for s in ARCHIVES}:
        pairs, layout = _archive(canonical(name, ARCHIVES), seed), "NCT"
    else:
        if name in JNU:
            data, layout = _jnu(name)
        with np.load(data, allow_pickle=False) as f:
            pairs = [(f[f"X_{s}"], f[f"y_{s}"]) for s in ("train", "val", "test")]

    encoder = LabelEncoder().fit(np.asarray(pairs[0][1]).ravel())
    if len(encoder.classes_) < 2:
        raise ValueError("训练集至少需要两个类别。")
    labels = list(map(str, encoder.classes_))
    if name in JNU and labels == ["0", "1", "2", "3"]:
        labels = list(JNU_LABELS)
    parts = []
    for x, raw in pairs:
        try:
            y = encoder.transform(np.asarray(raw).ravel())
        except ValueError as exc:
            raise ValueError("验证集或测试集含训练集没有的类别。") from exc
        if x.ndim != 3 or not x.size or len(x) != len(y):
            raise ValueError("每个划分均需非空三维 X，以及每条序列对应的一个标签。")
        if layout == "NCT":
            x = x.transpose(0, 2, 1)
        if limit_per_class is not None:
            rng = np.random.default_rng(seed)
            ids = np.sort(
                np.concatenate(
                    [rng.permutation(np.flatnonzero(y == c))[:limit_per_class] for c in np.unique(y)]
                )
            )
            x, y = x[ids], y[ids]
        x = np.ascontiguousarray(x[:, :max_timepoints], dtype=np.float32)
        if x.shape[1] < 2 or not np.isfinite(x).all() or (parts and x.shape[1:] != parts[0].x.shape[1:]):
            raise ValueError("各划分的通道数、时间步需相同，至少两个时间步且不能含 NaN/Inf。")
        parts.append(Samples(torch.from_numpy(x), torch.as_tensor(y, dtype=torch.long)))
    return ClassData(*parts, labels)
