# 循环与卷积

[模型索引](../README.md) · [注册表](../../catalog.py) · [贡献规则](../../../../CONTRIBUTING.md)

RNN、LSTM、GRU 和 CNN-LSTM 共用多步预测头。更换循环单元请改各自的 `Model`，修改四者共用的输出方式再动 `_recurrent.py`。

`Model(configs)` 接收历史与解码器参数，个别文件通过 `build(cfg, train_x=None)` 调整专属配置。 推荐经 [make_model](../../neural.py) 构造，默认输出 `[B,H]`。

`T` 为历史长度，`H` 为预测步数。表中使用公开名称，带加号的插件不改变模型定位。

| 公开名称 | 源文件 | 方法与约束 |
| --- | --- | --- |
| `RNN` | [`rnn.py`](rnn.py) | 用普通循环单元编码窗口，最后一个隐状态一次输出所有预测步。 |
| `LSTM` | [`lstm.py`](lstm.py) | 用记忆单元和输入、遗忘、输出门编码历史，线性层读取末状态。 |
| `GRU` | [`gru.py`](gru.py) | 用更新门和重置门编码历史，线性层读取末状态并直接预测多步。 |
| `CNN-LSTM` | [`cnn_lstm.py`](cnn_lstm.py) | 先以一维卷积提取相邻时间步的局部模式，再用 LSTM 编码整段历史。 |
| `SegRNN` | [`segrnn.py`](segrnn.py) | 按固定长度分段，将每段映射为向量再进行循环编码与解码。 |
| `SCINet` | [`scinet.py`](scinet.py) | 递归分离奇偶时间点，让两支特征交互后按时间顺序合并。T ≥ 8。奇数长度在内部补齐。 |
| `MICN` | [`micn.py`](micn.py) | 用多尺度卷积同时提取短期变化和跨时间段的模式。 |
| `TimesNet` | [`timesnet.py`](timesnet.py) | 从频谱选择主要周期，按周期重排窗口后执行二维卷积。评估周期由训练窗口固定，避免同批序列互相影响。 |

[`__init__.py`](__init__.py) 标记此目录为 Python 包。 [`_recurrent.py`](_recurrent.py) 负责循环层、可选卷积与多步读出。

在仓库根目录运行 `python -m unittest discover -s tests -p "test_models.py"`，详见 [测试说明](../../../../tests/README.md)。
