"""GRU · 用更新门和重置门编码历史，线性层读取末状态并直接预测多步。"""

from torch import nn

from ._recurrent import RecurrentForecast


class Model(RecurrentForecast):
    def __init__(self, configs):
        super().__init__(configs, nn.GRU)
