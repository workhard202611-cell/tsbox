"""CNN-LSTM · 先以一维卷积提取相邻时间步的局部模式，再用 LSTM 编码整段历史。"""

from torch import nn

from ._recurrent import RecurrentForecast


class Model(RecurrentForecast):
    def __init__(self, configs):
        super().__init__(configs, nn.LSTM, convolution=True)
