"""每个窗口各通道独立提取特征，不使用标签或其它窗口的统计量。"""

import numpy as np

STAT_NAMES = (
    "mean",
    "std",
    "min",
    "max",
    "q25",
    "median",
    "q75",
    "rms",
    "mean_abs",
    "skew",
    "excess_kurtosis",
    "slope",
    "zero_crossing",
    "spectral_entropy",
    "dominant_frequency",
    "band0",
    "band1",
    "band2",
    "band3",
)


def _channels(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] < 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("输入应是有限的 [N,T,C] 数组，T 至少为 2。")
    return x.transpose(0, 2, 1)


def window_stats(x):
    """返回 [N,19*C]。主频单位为周期/采样点，频带按频率索引等分。"""
    x = _channels(x)
    mean, std = x.mean(-1), x.std(-1)
    centered = x - mean[..., None]
    z = centered / np.maximum(std[..., None], 1e-12)
    t = np.linspace(-1, 1, x.shape[-1])
    spectrum = np.abs(np.fft.rfft(centered)) ** 2
    spectrum[..., 0] = 0
    spectrum /= np.maximum(spectrum.sum(-1, keepdims=True), 1e-24)
    entropy = -(spectrum * np.log(np.maximum(spectrum, 1e-24))).sum(-1)
    dominant = np.fft.rfftfreq(x.shape[-1])[spectrum.argmax(-1)]
    values = [
        mean,
        std,
        x.min(-1),
        x.max(-1),
        *np.quantile(x, [0.25, 0.5, 0.75], axis=-1),
        np.sqrt((x * x).mean(-1)),
        np.abs(x).mean(-1),
        (z**3).mean(-1),
        (z**4).mean(-1) - 3,
        (centered * t).sum(-1) / (t * t).sum(),
        np.diff(np.signbit(x), axis=-1).mean(-1),
        entropy / max(np.log(spectrum.shape[-1]), 1),
        np.where(std < 1e-12, 0, dominant),
        *(part.sum(-1) for part in np.array_split(spectrum, 4, axis=-1)),
    ]
    return np.stack(values, axis=-1).reshape(len(x), -1).astype(np.float32)


def vibration_features(x, sample_rate=50000):
    """JNU 13 项特征。均值、标准差、RMS、峰峰值、偏度、Pearson 峭度、峰值因子、
    频谱质心与主频 (Hz)，再按 0/1/5/10/25 kHz 分带统计功率占比。
    """
    from scipy.stats import kurtosis, skew

    if sample_rate <= 0:
        raise ValueError("采样频率需为正。")
    x = _channels(x)
    centered = x - x.mean(-1, keepdims=True)
    rms = np.sqrt((x * x).mean(-1))
    spectrum = np.abs(np.fft.rfft(centered * np.hanning(x.shape[-1]))) ** 2
    freq = np.fft.rfftfreq(x.shape[-1], d=1 / sample_rate)
    spectrum /= np.maximum(spectrum.sum(-1, keepdims=True), 1e-20)
    values = [
        x.mean(-1),
        x.std(-1),
        rms,
        np.ptp(x, axis=-1),
        np.nan_to_num(skew(centered, axis=-1, bias=False)),
        np.nan_to_num(kurtosis(centered, axis=-1, bias=False, fisher=False)),
        np.abs(x).max(-1) / np.maximum(rms, 1e-12),
        spectrum @ freq,
        freq[spectrum.argmax(-1)],
    ]
    for lo, hi in ((0, 1000), (1000, 5000), (5000, 10000), (10000, 25000)):
        values.append(spectrum[..., (freq >= lo) & (freq < hi)].sum(-1))
    return np.stack(values, axis=-1).reshape(len(x), -1).astype(np.float32)
