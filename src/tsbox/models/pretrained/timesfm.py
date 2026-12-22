"""TimesFM · 在本机加载 TimesFM 3.0 权重，输出点预测或 0.1 至 0.9 的九个分位数。"""

import os
from pathlib import Path

import numpy as np


def _load(checkpoint, device, batch_size):
    if checkpoint is None:
        checkpoint = os.getenv("TSBOX_TIMESFM_DIR", "weights/timesfm-3.0-pytorch")
    path = Path(checkpoint).expanduser().resolve()
    for file in ("model.safetensors", "config.json"):
        if not (path / file).is_file():
            raise ValueError(
                f"TimesFM 本地目录缺少 {path / file}，请指定含权重与配置的 checkpoint 目录。"
            )
    try:
        from timesfm3 import ModelConfig, TimesFM3Evaluator
    except ImportError as exc:
        raise ImportError("本地推理请先安装 timesfm==3.0.2。") from exc
    config = ModelConfig(
        checkpoint_path=str(path),
        device=str(device),
        per_core_batch_size=batch_size,
        local_files_only=True,
    )
    return TimesFM3Evaluator(config)


class TimesFM:
    """输入 [B,T,C]，默认末列为预测目标。其余列只作为历史协变量。"""

    def __init__(self, horizon, *, checkpoint=None, device="cpu", batch_size=4):
        if horizon < 1 or batch_size < 1:
            raise ValueError("预测步数和批大小需为正。")
        self.horizon = horizon
        self.evaluator = _load(checkpoint, device, batch_size)

    def _forecast(self, x, quantiles, targets, known_covariates):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 3 or not x.size or not 1 <= targets <= x.shape[2] or not np.isfinite(x).all():
            raise ValueError("TimesFM 输入应为有限的 [B,T,C] 窗口，targets 需在 1 到 C 之间。")
        if x.shape[1] > 15360:
            raise ValueError("TimesFM 3.0 最多使用 15360 个历史步，请缩短 seq_len。")
        contexts = [s[:, -1] if targets == 1 else s[:, -targets:].T for s in x]
        covariates = [s[:, :-targets].T for s in x] if x.shape[-1] > targets else None
        known = None
        if known_covariates is not None:
            a = np.asarray(known_covariates, dtype=np.float32)
            if (
                a.ndim != 3
                or a.shape[:2] != (len(x), x.shape[1] + self.horizon)
                or not a.size
                or not np.isfinite(a).all()
            ):
                raise ValueError("已知协变量应为有限的 [B,T+H,D]，请同时提供历史和未来的计划值。")
            known = [row.T for row in a]
        outputs = self.evaluator.predict_batch(
            contexts=contexts,
            horizon=self.horizon,
            past_only_covariates=covariates,
            past_future_covariates=known,
            return_quantiles=quantiles,
            use_symmetric_averaging=False,
            # 调用方传入的是标准化数据，不能在这个尺度将功率预测裁为非负数。
            make_positive=False,
            sort_quantiles=True,
        )
        result = np.stack([out.quantiles if quantiles else out.forecast for out in outputs])
        expected = (len(x),) + ((targets,) if targets > 1 else ()) + (self.horizon,)
        if quantiles:
            expected += (9,)
        if result.shape != expected or not np.isfinite(result).all():
            raise ValueError(f"TimesFM 输出异常，预期 {expected}，实际 {result.shape}。")
        return result

    def predict(self, x, targets=1, *, known_covariates=None):
        """known_covariates 仅可传入起报时已知的完整日历、计划等 [B,T+H,D] 数组。"""
        return self._forecast(x, False, targets, known_covariates)

    def predict_quantiles(self, x, targets=1, *, known_covariates=None):
        """返回 0.1 至 0.9 分位数。单目标 [B,H,9]，多目标 [B,targets,H,9]。"""
        return self._forecast(x, True, targets, known_covariates)
