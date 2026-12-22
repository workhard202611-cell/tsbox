"""LSTM · 用记忆单元和输入、遗忘、输出门编码历史，线性层读取末状态。"""

from torch import nn

from ._recurrent import RecurrentForecast


class Model(RecurrentForecast):
    def __init__(self, configs):
        super().__init__(configs, nn.LSTM)
