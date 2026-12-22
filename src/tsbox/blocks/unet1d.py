"""UNet1D · 以跳跃连接拼接不同时间分辨率的特征，再投影回原通道。"""

from tsbox.layers.encoders import FeatureBlock, UNet


class UNet1D(FeatureBlock):
    def __init__(self, channels, width=16):
        super().__init__(UNet, channels, width)
