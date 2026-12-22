"""InceptionTime · 并行提取多尺度卷积和池化特征，再投影回原通道。"""

from tsbox.layers.encoders import FeatureBlock, InceptionUnit


class InceptionTime(FeatureBlock):
    def __init__(self, channels, width=16):
        super().__init__(InceptionUnit, channels, width)
