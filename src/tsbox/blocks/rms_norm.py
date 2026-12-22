"""RMSNorm · 按通道均方根归一化，保留可学习的缩放系数。"""

from tsbox.models.dynamics.mambasimple import RMSNorm as _RMSNorm


class RMSNorm(_RMSNorm):
    """按最后一维的均方根归一化，保留可训练的通道缩放。"""

    def __init__(self, channels, eps=1e-5):
        super().__init__(channels, eps)
