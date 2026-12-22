"""RNN · 用普通循环单元编码窗口，最后一个隐状态一次输出所有预测步。"""

from torch import nn

from ._recurrent import RecurrentForecast


class Model(RecurrentForecast):
    def __init__(self, configs):
        super().__init__(configs, nn.RNN)
