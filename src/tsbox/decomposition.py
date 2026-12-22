"""逐历史窗口分解。返回 [时间, modes + 1]，末列统一保存未解释的剩余量。"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d
from scipy.signal import correlate, find_peaks, firwin, hilbert

from .catalog import canonical

DECOMPOSITIONS = ("SSA", "SGMD", "FMD", "ITD", "LMD", "EMD", "EEMD", "CEEMDAN", "VMD", "Wavelet", "FFT")


def _trajectory_modes(x, width, modes):
    # 轨迹矩阵、奇异向量投影、反对角线平均。
    trajectory = np.lib.stride_tricks.sliding_window_view(x, width)
    u, s, v = np.linalg.svd(trajectory, full_matrices=False)
    count = np.convolve(np.ones(len(u)), np.ones(width))
    return np.array([np.convolve(u[:, i] * s[i], v[i]) / count for i in range(min(modes, len(s)))])


def _sgmd(x, modes):
    """按主频选嵌入维度，将高度相关的重构分量合并。"""
    peak = np.abs(np.fft.rfft(x)).argmax()
    width = int(1.2 * len(x) / peak) if peak else len(x) // 3
    width = max(2, min(width, len(x) // 2, 64))
    # 轨迹矩阵的右奇异向量也是 (XᵀX)² 的特征向量，避免显式平方。
    parts = _trajectory_modes(x, width, width)
    centered = parts - parts.mean(1, keepdims=True)
    centered /= np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)
    available = np.ones(width, dtype=bool)
    out = np.zeros((modes, len(x)))
    energy = np.sum((x - x.mean()) ** 2)
    for i in range(modes):
        if not available.any():
            break
        first = available.argmax()
        group = available & (centered @ centered[first] >= 0.95)
        group[first] = True
        out[i] = parts[group].sum(0)
        available[group] = False
        if np.sum((x - out.sum(0)) ** 2) <= 0.01 * energy:
            break
    return out


def _envelope_period(y):
    env = np.abs(hilbert(y))
    env -= env.mean()
    ac = correlate(env, env)[len(env) - 1 :]
    zeros = np.flatnonzero(ac <= 0)
    if not len(zeros) or zeros[0] >= len(y) // 2:
        return 1
    start = max(1, zeros[0])
    return start + ac[start : len(y) // 2 + 1].argmax()


def _fmd(x, modes):
    """FMD 的短窗实现。滤波器组初始化，按一阶相关峭度迭代，再淘汰冗余分量。"""
    taps = min(29, len(x) // 4 * 2 + 1)
    bands = max(5, modes)
    signals = np.zeros((bands, len(x)))
    scores = np.zeros(bands)
    if np.ptp(x) == 0:
        return signals[:modes]
    padded = np.pad(x - x.mean(), (taps - 1, 0))
    z = np.lib.stride_tricks.sliding_window_view(padded, taps)[:, ::-1].copy()
    # 对同一个窗口可复用正规矩阵。伪逆兼容短窗口的秩亏情形。
    inverse = np.linalg.pinv(z.T @ z, hermitian=True, rcond=1e-8)
    for i in range(bands):
        edges = np.clip([i / bands, (i + 1) / bands], 1e-6, 1 - 1e-6)
        f = firwin(taps, edges, window="hann", pass_zero=False)
        f /= np.linalg.norm(f)
        for step in range(12):
            y = z @ f
            lag = _envelope_period(y)
            pair = y[lag:] * y[:-lag]
            score = (pair @ pair) / max((y @ y) ** 2, 1e-24)
            if not step or score > scores[i]:
                signals[i], scores[i] = y, score
            grad = z[lag:].T @ (pair * y[:-lag]) + z[:-lag].T @ (pair * y[lag:])
            direction = inverse @ grad
            norm = np.linalg.norm(direction)
            if norm < 1e-12:
                break
            f = direction / norm
    normalized = signals - signals.mean(1, keepdims=True)
    normalized /= np.maximum(np.linalg.norm(normalized, axis=1, keepdims=True), 1e-12)
    corr = np.abs(normalized @ normalized.T)
    np.fill_diagonal(corr, -1)
    keep = np.ones(bands, dtype=bool)
    for _ in range(bands - modes):
        a, b = np.unravel_index(corr.argmax(), corr.shape)
        drop = a if scores[a] < scores[b] else b
        keep[drop] = False
        corr[drop, :] = corr[:, drop] = -1
    return signals[keep]


def _itd(x):
    high, low = find_peaks(x)[0], find_peaks(-x)[0]
    if not len(high) or not len(low):
        return np.zeros_like(x)
    ix = np.union1d(high, low)
    centers = (np.interp(ix, high, x[high]) + np.interp(ix, low, x[low])) / 2
    knots = np.r_[0, ix, len(x) - 1]
    centers = np.pad(centers, 1, mode="edge")
    step = np.diff(x[knots])
    slopes = np.divide(np.diff(centers), step, out=np.zeros_like(step), where=step != 0)
    piece = np.searchsorted(knots[1:-1], np.arange(len(x)), side="right")
    baseline = centers[piece] + slopes[piece] * (x - x[knots[piece]])
    return x - baseline


def _lmd(x):
    # 相邻极值的局部均值和幅度，反复解调后提取乘积函数。
    h, envelope = x.copy(), np.ones_like(x)
    best, score, stale = np.zeros_like(x), np.inf, 0
    for _ in range(10):
        ix = np.union1d(find_peaks(h)[0], find_peaks(-h)[0])
        if len(ix) < 3:
            break
        ix = np.r_[0, ix, len(h) - 1]
        gaps = np.diff(ix)
        span = max(3, 2 * int(np.mean(gaps) / 2) + 1)
        pair = np.stack([(h[ix[:-1]] + h[ix[1:]]) / 2, np.abs(np.diff(h[ix])) / 2])
        local = np.repeat(pair, gaps, axis=1)
        local = np.pad(local, ((0, 0), (0, 1)), mode="edge")
        for _ in range(3):
            local = uniform_filter1d(local, span, mode="mirror")
        mean, amp = local
        amp = np.maximum(amp, 1e-9 * max(1, np.max(np.abs(h))))
        h = (h - mean) / amp
        envelope *= amp
        # 局部最优停止：记录包络与 1 的偏差及峰度，连续两轮未改善则退回最佳分量。
        centered = amp - amp.mean()
        kurtosis = (centered**4).mean() / max((centered**2).mean() ** 2, 1e-20)
        current = np.sqrt(np.mean((amp - 1) ** 2)) + abs(kurtosis - 3)
        if current < score:
            best, score, stale = envelope * h, current, 0
        else:
            stale += 1
        if stale == 2 or np.mean(np.abs(amp - 1)) < 0.05:
            break
    return best


def _imf(x):
    """用上下包络均值筛取第一个经验模态，最多筛分 10 次。"""
    h = x.copy()
    t = np.arange(len(x))
    for i in range(10):
        high, low = find_peaks(h)[0], find_peaks(-h)[0]
        if not len(high) or not len(low):
            return np.zeros_like(x) if i == 0 else h
        envelopes = []
        for peaks in (high, low):
            # 包络端点取最近极值，避免样条在窗口外推时发散。
            knots = np.r_[0, peaks, len(x) - 1]
            vals = np.pad(h[peaks], 1, mode="edge")
            envelopes.append(CubicSpline(knots, vals, bc_type="natural")(t))
        correction = (envelopes[0] + envelopes[1]) / 2
        h -= correction
        if np.linalg.norm(correction) < 0.02 * np.linalg.norm(h):
            break
    return h


def _extract(x, modes, component):
    residual = x.copy()
    parts = np.zeros((modes, len(x)))
    for i in range(modes):
        parts[i] = component(residual)
        residual -= parts[i]
        if not parts[i].any():
            break
    return parts


def _ensemble(x, modes, seed, repeats, noise, adaptive):
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((repeats, len(x)))
    if not adaptive:
        return np.mean([_extract(x + noise * x.std() * w, modes, _imf) for w in white], axis=0)
    noise_modes = [_extract(w, modes - 1, _imf) for w in white]
    components = np.zeros((modes, len(x)))
    residual = x.copy()
    for i in range(modes):
        if len(find_peaks(residual)[0]) + len(find_peaks(-residual)[0]) <= 2:
            break
        perturb = white if i == 0 else np.stack([w[i - 1] for w in noise_modes])
        perturb = perturb / np.maximum(perturb.std(axis=1, keepdims=True), 1e-10)
        noisy = residual + noise * residual.std() * perturb
        components[i] = np.mean([_imf(row) for row in noisy], axis=0)
        residual -= components[i]
    return components


def _vmd(x, modes):
    """变分模态分解。镜像延拓，交替更新窄带谱与中心频率，噪声容忍项 tau=0。"""
    pad = len(x) // 2
    extended = np.pad(x, pad, mode="symmetric")
    freqs = np.fft.rfftfreq(len(extended))
    spectrum = np.fft.rfft(extended)
    u = np.zeros((modes, len(freqs)), dtype=complex)
    centers = np.arange(modes) / (2 * modes)
    for _ in range(150):
        old = u.copy()
        remainder = spectrum - u.sum(axis=0)
        for i in range(modes):
            remainder += u[i]
            u[i] = remainder / (1 + 2000 * (freqs - centers[i]) ** 2)
            remainder -= u[i]
            power = np.abs(u[i]) ** 2
            if power.sum() > 1e-18:
                centers[i] = np.dot(freqs, power) / power.sum()
        if np.linalg.norm(u - old) <= 1e-6 * max(np.linalg.norm(u), 1e-10):
            break
    parts = np.fft.irfft(u[np.argsort(centers)], n=len(extended))
    return parts[:, pad : pad + len(x)]


def _wavelet(x, modes):
    import pywt

    wave = pywt.Wavelet("db2")
    level = min(modes, pywt.dwt_max_level(len(x), wave.dec_len))
    coeffs = pywt.wavedec(x, wave, level=level)
    parts = np.zeros((modes, len(x)))
    for i in range(level):
        selected = [np.zeros_like(c) for c in coeffs]
        selected[-1 - i] = coeffs[-1 - i]
        parts[i] = pywt.waverec(selected, wave)[: len(x)]
    return parts


def wavelet_denoise(signal, levels=2, mode="soft"):
    """db8 离散小波分解。按各层细节的 SURE 风险选择阈值并保留近似系数。"""
    import pywt

    x = np.asarray(signal, dtype=float)
    level = min(levels, pywt.dwt_max_level(len(x), 16))
    if level < 1 or mode not in {"soft", "hard"}:
        raise ValueError("db8 去噪至少需要 30 点和 1 层，mode 取 soft 或 hard。")
    coeffs = pywt.wavedec(x, "db8", level=level)
    for d in coeffs[1:]:
        sigma = np.median(np.abs(d - np.median(d))) / 0.67449
        if sigma < 1e-12:
            continue
        sq = np.sort((d / sigma) ** 2)
        k = np.arange(1, len(d) + 1)
        risk = len(d) - 2 * k + np.cumsum(sq) + (len(d) - k) * sq
        threshold = sigma * np.sqrt(sq[risk.argmin()])
        if threshold > 0:
            d[:] = pywt.threshold(d, threshold, mode=mode)
    return pywt.waverec(coeffs, "db8")[: len(x)]


def decompose(signal, method="SSA", modes=3, *, seed=2026, repeats=6, noise=0.15):
    """对一段已观测信号分解。模态不足时补零，所有列逐行相加可还原原信号。"""
    x = np.asarray(signal, dtype=float)
    method = canonical(method, DECOMPOSITIONS)
    if x.ndim != 1 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError("分解需要至少 4 个连续有效的一维观测。")
    if not 1 <= modes <= len(x) // 2 or repeats < 1 or noise < 0:
        raise ValueError("modes 取 1 至窗口长度的一半，repeats 为正，noise 非负。")
    if method == "SSA":
        components = _trajectory_modes(x, max(modes, min(len(x) // 3, 64)), modes)
    elif method == "SGMD":
        components = _sgmd(x, modes)
    elif method == "FMD":
        components = _fmd(x, modes)
    elif method in {"ITD", "EMD", "LMD"}:
        components = _extract(x, modes, {"ITD": _itd, "EMD": _imf, "LMD": _lmd}[method])
    elif method in {"EEMD", "CEEMDAN"}:
        components = _ensemble(x, modes, seed, repeats, noise, method == "CEEMDAN")
    elif method == "Wavelet":
        components = _wavelet(x, modes)
    elif method == "VMD":
        components = _vmd(x, modes)
    else:
        spectrum = np.fft.rfft(x)
        peaks = np.argsort(-np.abs(spectrum[1:]))[:modes] + 1
        selected = np.zeros((modes, len(spectrum)), dtype=complex)
        selected[np.arange(modes), peaks] = spectrum[peaks]
        components = np.fft.irfft(selected, n=len(x))
    return np.column_stack([components.T, x - components.sum(0)])
