"""ResBlock1D · 用 7、5、3 三个核宽的残差单元提取局部形态。"""

from tsbox.layers.encoders import FeatureBlock, ResidualUnit


class ResBlock1D(FeatureBlock):
    def __init__(self, channels, width=16):
        super().__init__(ResidualUnit, channels, width)
